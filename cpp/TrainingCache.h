#pragma once
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#include "../dependencies/eigen-3.4.0/Eigen/Dense"
#include "functions.h"

using namespace Eigen;

// Rows for which all given terms of a term are non-zero, in ascending order.
typedef std::vector<int> GivenTermRows;

// Assigns each row to a bin containing a range of adjacent values of a predictor. Equal values are always in the same bin.
struct PredictorBins
{
    std::vector<std::uint16_t> bin_of_row;
    std::vector<double> lower; // The lowest value in each bin
    std::vector<double> upper; // The highest value in each bin
    bool has_zero{false};

    size_t size() const { return lower.size(); }
};

// Weighted sums over the rows in a bin. x is measured relative to the lowest value in the bin, which avoids loss of precision.
struct WeightSums
{
    double weight{0.0};
    double x{0.0};
    double xx{0.0};
    double count{0.0};
};

struct GradientSums
{
    double gradient{0.0};
    double x_gradient{0.0};
};

inline PredictorBins calculate_predictor_bins(const Ref<const VectorXd> &x, size_t max_bins)
{
    PredictorBins output;
    const size_t rows{static_cast<size_t>(x.size())};
    max_bins = std::min(std::max(max_bins, static_cast<size_t>(1)), static_cast<size_t>(std::numeric_limits<std::uint16_t>::max()));
    output.bin_of_row.resize(rows);
    const VectorXi sorted_rows{sort_indexes_ascending(x)};

    auto value_differs_from_previous = [&](size_t i)
    { return !is_approximately_equal(x[sorted_rows[i]], x[sorted_rows[i - 1]]); };
    size_t distinct_values{1};
    for (size_t i = 1; i < rows; ++i)
        distinct_values += value_differs_from_previous(i);
    const bool each_value_gets_its_own_bin{distinct_values <= max_bins};

    size_t bin_start{0};
    for (size_t i = 0; i < rows; ++i)
    {
        const double value{x[sorted_rows[i]]};
        bool start_new_bin{i == 0};
        if (i > 0 && output.size() < max_bins && value_differs_from_previous(i))
        {
            // Aims for bins of equal size, given the rows and bins that remain
            const size_t bins_left_including_current{max_bins - output.size() + 1};
            start_new_bin = each_value_gets_its_own_bin || (i - bin_start) * bins_left_including_current >= rows - bin_start;
        }
        if (start_new_bin)
        {
            bin_start = i;
            output.lower.push_back(value);
            output.upper.push_back(value);
        }
        output.upper.back() = value;
        output.bin_of_row[sorted_rows[i]] = static_cast<std::uint16_t>(output.size() - 1);
        output.has_zero = output.has_zero || is_approximately_zero(value);
    }
    return output;
}

// Holds the negative gradient together with quantities that can be reused between terms and boosting steps when estimating terms. Must be
// recreated when X changes. Thread safe, except for begin_estimation which must not be called while terms are being estimated.
class TrainingCache
{
public:
    typedef std::vector<std::uint64_t> Key; // Identifies given terms. Prefixed with the base term when identifying weight sums.

    TrainingCache(const MatrixXd &X, size_t max_bins)
        : X{X}, max_bins{max_bins}, predictors(static_cast<size_t>(X.cols())),
          max_bytes{std::max(static_cast<size_t>(X.size()) * sizeof(double) / 2, MIN_BYTES)}
    {
    }

    // Must be called each time the negative gradient or sample weights may have changed.
    void begin_estimation(const VectorXd &negative_gradient, const VectorXd &sample_weight, bool sample_weight_has_changed = true)
    {
        ++estimation;
        if (sample_weight_has_changed || weight_version == 0)
            ++weight_version;
        if (memory_was_insufficient)
        {
            remove_entries_not_used_recently(rows_entries);
            remove_entries_not_used_recently(weight_entries);
            memory_was_insufficient = false;
        }
        this->sample_weight = &sample_weight;
        weighted_gradient = negative_gradient.array() * sample_weight.array();
        sum_weight = sample_weight.sum();
        sum_gradient = weighted_gradient.sum();
        mean_gradient = sum_gradient / sum_weight;
        // The error that remains if only an intercept is added
        null_error = (weighted_gradient.array() * (negative_gradient.array() - mean_gradient)).sum();
    }

    const VectorXd &get_weighted_gradient() const { return weighted_gradient; }
    double get_sum_weight() const { return sum_weight; }
    double get_sum_gradient() const { return sum_gradient; }
    double get_mean_gradient() const { return mean_gradient; }
    double get_null_error() const { return null_error; }

    const PredictorBins &get_predictor_bins(size_t base_term)
    {
        Predictor &predictor{predictors[base_term]};
        std::call_once(predictor.calculated, [&]
                       { predictor.bins = calculate_predictor_bins(X.col(base_term), max_bins); });
        return predictor.bins;
    }

    template <typename Calculate>
    std::shared_ptr<const GivenTermRows> get_rows(const Key &given_terms_key, const Calculate &calculate)
    {
        std::shared_ptr<RowsEntry> entry{find_or_create(rows_entries, given_terms_key)};
        std::lock_guard<std::mutex> lock(entry->mutex);
        if (!entry->rows)
        {
            entry->rows = std::make_shared<const GivenTermRows>(calculate());
            account_for_memory(rows_entries, given_terms_key, entry, entry->rows->capacity() * sizeof(int));
        }
        return entry->rows;
    }

    std::shared_ptr<const std::vector<WeightSums>> get_weight_sums(size_t base_term, const GivenTermRows *rows, const Key &given_terms_key)
    {
        Key key;
        key.reserve(given_terms_key.size() + 1);
        key.push_back(base_term);
        key.insert(key.end(), given_terms_key.begin(), given_terms_key.end());
        std::shared_ptr<WeightEntry> entry{find_or_create(weight_entries, key)};
        std::lock_guard<std::mutex> lock(entry->mutex);
        if (entry->weight_version != weight_version)
        {
            const bool is_new{!entry->sums};
            entry->sums = std::make_shared<const std::vector<WeightSums>>(calculate_weight_sums(base_term, rows));
            entry->weight_version = weight_version;
            if (is_new)
                account_for_memory(weight_entries, key, entry, entry->sums->size() * sizeof(WeightSums));
        }
        return entry->sums;
    }

    void calculate_gradient_sums(size_t base_term, const GivenTermRows *rows, std::vector<GradientSums> &output)
    {
        const PredictorBins &bins{get_predictor_bins(base_term)};
        output.assign(bins.size(), GradientSums{});
        const double *x{X.col(base_term).data()};
        for_each_row(rows, [&](Eigen::Index row)
                     {
                         const size_t bin{bins.bin_of_row[row]};
                         const double gradient{weighted_gradient[row]};
                         output[bin].gradient += gradient;
                         output[bin].x_gradient += (x[row] - bins.lower[bin]) * gradient; });
    }

private:
    static constexpr size_t MIN_BYTES{static_cast<size_t>(64) * 1024 * 1024};
    static constexpr size_t BYTES_OF_OVERHEAD_PER_ENTRY{256}; // Approximately, for the map node, key, mutex, pointers and counters

    struct Predictor
    {
        std::once_flag calculated;
        PredictorBins bins;
    };

    struct RowsEntry
    {
        std::mutex mutex;
        std::shared_ptr<const GivenTermRows> rows;
        size_t last_used{0};
        size_t bytes{0};
    };

    struct WeightEntry
    {
        std::mutex mutex;
        std::shared_ptr<const std::vector<WeightSums>> sums;
        size_t weight_version{0};
        size_t last_used{0};
        size_t bytes{0};
    };

    const MatrixXd &X;
    size_t max_bins;
    std::vector<Predictor> predictors;
    std::mutex mutex;
    std::map<Key, std::shared_ptr<RowsEntry>> rows_entries;
    std::map<Key, std::shared_ptr<WeightEntry>> weight_entries;
    size_t max_bytes;
    size_t bytes_used{0};
    bool memory_was_insufficient{false};
    size_t estimation{0};
    size_t weight_version{0};
    const VectorXd *sample_weight{nullptr};
    VectorXd weighted_gradient;
    double sum_weight{0.0};
    double sum_gradient{0.0};
    double mean_gradient{0.0};
    double null_error{0.0};

    template <typename Function>
    void for_each_row(const GivenTermRows *rows, const Function &function) const
    {
        if (rows == nullptr)
        {
            for (Eigen::Index row = 0; row < X.rows(); ++row)
                function(row);
        }
        else
        {
            for (int row : *rows)
                function(row);
        }
    }

    std::vector<WeightSums> calculate_weight_sums(size_t base_term, const GivenTermRows *rows)
    {
        const PredictorBins &bins{get_predictor_bins(base_term)};
        std::vector<WeightSums> output(bins.size());
        const double *x{X.col(base_term).data()};
        const VectorXd &weights{*sample_weight};
        for_each_row(rows, [&](Eigen::Index row)
                     {
                         const size_t bin{bins.bin_of_row[row]};
                         const double value{x[row] - bins.lower[bin]};
                         const double weight{weights[row]};
                         output[bin].weight += weight;
                         output[bin].x += value * weight;
                         output[bin].xx += value * value * weight;
                         output[bin].count += 1.0; });
        return output;
    }

    template <typename Entry>
    std::shared_ptr<Entry> find_or_create(std::map<Key, std::shared_ptr<Entry>> &entries, const Key &key)
    {
        std::lock_guard<std::mutex> lock(mutex);
        std::shared_ptr<Entry> &entry{entries[key]};
        if (!entry)
            entry = std::make_shared<Entry>();
        entry->last_used = estimation;
        return entry;
    }

    // An entry that does not fit is forgotten. It is still valid for those who already hold a pointer to it.
    template <typename Entry>
    void account_for_memory(std::map<Key, std::shared_ptr<Entry>> &entries, const Key &key, const std::shared_ptr<Entry> &entry, size_t bytes)
    {
        bytes += key.size() * sizeof(Key::value_type) + BYTES_OF_OVERHEAD_PER_ENTRY;
        std::lock_guard<std::mutex> lock(mutex);
        if (bytes_used + bytes > max_bytes)
        {
            memory_was_insufficient = true;
            auto it = entries.find(key);
            if (it != entries.end() && it->second == entry)
                entries.erase(it);
            return;
        }
        entry->bytes = bytes;
        bytes_used += bytes;
    }

    template <typename Entry>
    void remove_entries_not_used_recently(std::map<Key, std::shared_ptr<Entry>> &entries)
    {
        // Main effects and interactions are estimated separately, so a boosting step may use two estimations.
        const size_t estimations_to_keep{4};
        for (auto it = entries.begin(); it != entries.end();)
        {
            if (it->second->last_used + estimations_to_keep <= estimation)
            {
                bytes_used -= it->second->bytes;
                it = entries.erase(it);
            }
            else
                ++it;
        }
    }
};

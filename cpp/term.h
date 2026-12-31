#pragma once
#include <string>
#include <limits>
#include <functional>
#include <vector>
#include <memory>
#include <algorithm>
#include "../dependencies/eigen-3.4.0/Eigen/Dense"
#include "functions.h"
#include "constants.h"
#include "TrainingCache.h"
#include "Spline.h"

using namespace Eigen;

struct InteractionConstraintsTest
{
    bool term_adheres_to_combination;
    bool at_least_one_term_found_in_combination;
};

// Weighted sums over all rows of the values of a term (z), their squares and their products with the negative gradient.
struct TermSums
{
    double weight{0.0};
    double z{0.0};
    double zz{0.0};
    double gradient{0.0};
    double z_gradient{0.0};

    // Adds a constant to the values
    void shift(double constant)
    {
        zz += constant * (2.0 * z + constant * weight);
        z += constant * weight;
        z_gradient += constant * gradient;
    }

    void add(const TermSums &other)
    {
        weight += other.weight;
        z += other.z;
        zz += other.zz;
        gradient += other.gradient;
        z_gradient += other.z_gradient;
    }
};

struct CoefficientEstimate
{
    double coefficient{0.0};
    double mean_of_values{0.0};
    double error{std::numeric_limits<double>::infinity()};
};

class Term
{
private:
    size_t min_observations_in_split{0};
    double v{0.0};
    int monotonic_constraint;
    int interaction_constraint;
    bool linear_effects_only_in_this_boosting_step{false};
    double penalty_for_non_linearity{0.0};
    double penalty_for_interactions{0.0};
    double ridge_penalty{0.0};
    double ridge_penalty_weight{0.0};

    void find_best_split_point(const PredictorBins &bins, const std::vector<WeightSums> &weight_sums, const std::vector<GradientSums> &gradient_sums,
                               const TrainingCache &cache);
    void estimate_coefficient_only(const MatrixXd &X, const GivenTermRows *rows, const VectorXd &sample_weight, const TrainingCache &cache);
    CoefficientEstimate estimate_coefficient(const TermSums &sums, const TrainingCache &cache, double learning_rate);
    void use_estimate(const CoefficientEstimate &estimate);
    double calculate_penalty_factor_due_to_non_linearity_and_interactions();
    void prune_given_terms();
    void cleanup_when_this_term_was_added_as_a_given_term();
    void make_term_ineligible();
    void mark_rows_where_this_term_is_zero(const MatrixXd &X, std::vector<char> &row_is_not_zeroed) const;
    void add_to_cache_key(TrainingCache::Key &key) const;
    bool coefficient_adheres_to_monotonic_constraint(double coefficient);
    InteractionConstraintsTest test_interaction_constraints(const std::vector<size_t> &legal_interaction_combination);
    std::vector<size_t> get_unique_base_terms_used_in_this_term();
    bool term_uses_just_these_predictors(const std::vector<size_t> &predictor_indexes);

public:
    std::string name;
    size_t base_term; // Index of underlying term in X to use
    std::vector<Term> given_terms;
    double split_point;
    bool direction_right;
    double coefficient;
    VectorXd coefficient_steps; // Not used. Kept for compatibility with pickled models.
    double split_point_search_errors_sum;
    double mean_of_values; // Weighted average of the values of this term when the coefficient was estimated
    size_t ineligible_boosting_steps;
    bool can_be_used_as_a_given_term;
    double estimated_term_importance;
    double min_value_in_training{NAN_DOUBLE}; // NaN means no limit, for example in models saved by earlier versions
    double max_value_in_training{NAN_DOUBLE};
    std::string predictor_affiliation;
    // If present then the values are those of the spline. The predictors are base_term and, for interactions, the base_term of the only given term.
    std::shared_ptr<Spline> spline;

    Term(size_t base_term = 0, const std::vector<Term> &given_terms = std::vector<Term>(0), double split_point = NAN_DOUBLE, bool direction_right = false, double coefficient = 0);
    Term(const Term &other);
    Term(Term &&other) noexcept;
    Term &operator=(const Term &other) = default;
    Term &operator=(Term &&other) = default;
    ~Term();
    VectorXd calculate(const MatrixXd &X, bool cap_to_minmax_in_training = false);
    VectorXd calculate_contribution_to_linear_predictor(const MatrixXd &X, bool cap_to_minmax_in_training = false);
    void find_min_and_max_value_in_training(const MatrixXd &X);
    void cap_values_to_minmax_in_training(VectorXd &values) const;
    static bool equals_not_comparing_given_terms(const Term &p1, const Term &p2);
    static bool equals_given_terms(const Term &p1, const Term &p2);
    void estimate_split_point(const MatrixXd &X, const VectorXd &negative_gradient, const VectorXd &sample_weight, size_t bins, double v,
                              size_t min_observations_in_split, bool linear_effects_only_in_this_boosting_step,
                              double penalty_for_non_linearity, double penalty_for_interactions, double ridge_penalty,
                              double ridge_penalty_weight, bool estimate_coefficient_only = false, TrainingCache *cache = nullptr);
    size_t get_interaction_level();
    VectorXd calculate_without_interactions(const Ref<const VectorXd> &x);
    GivenTermRows calculate_rows_not_zeroed_by_given_terms(const MatrixXd &X) const;
    bool get_can_be_used_as_a_given_term();
    void set_monotonic_constraint(int constraint);
    int get_monotonic_constraint();
    double get_estimated_term_importance();

    friend bool operator==(const Term &p1, const Term &p2);
    friend class APLRRegressor;
    friend class APLRClassifier;
};

Term::Term(size_t base_term, const std::vector<Term> &given_terms, double split_point, bool direction_right, double coefficient)
    : name{""}, base_term{base_term}, given_terms{given_terms}, split_point{split_point}, direction_right{direction_right}, coefficient{coefficient},
      split_point_search_errors_sum{std::numeric_limits<double>::infinity()}, mean_of_values{0.0}, ineligible_boosting_steps{0}, can_be_used_as_a_given_term{false},
      monotonic_constraint{0}, interaction_constraint{0}, estimated_term_importance{NAN_DOUBLE}
{
}

Term::Term(const Term &other)
    : name{other.name}, base_term{other.base_term}, given_terms{other.given_terms}, split_point{other.split_point}, direction_right{other.direction_right},
      coefficient{other.coefficient}, coefficient_steps{other.coefficient_steps}, split_point_search_errors_sum{other.split_point_search_errors_sum},
      mean_of_values{other.mean_of_values},
      ineligible_boosting_steps{0}, can_be_used_as_a_given_term{other.can_be_used_as_a_given_term}, monotonic_constraint{other.monotonic_constraint},
      interaction_constraint{other.interaction_constraint}, estimated_term_importance{other.estimated_term_importance},
      min_value_in_training{other.min_value_in_training}, max_value_in_training{other.max_value_in_training},
      predictor_affiliation{other.predictor_affiliation}, spline{other.spline}
{
}

// Unlike when copying, ineligible_boosting_steps is kept, so that a vector of terms can grow without making its terms eligible
Term::Term(Term &&other) noexcept
    : monotonic_constraint{other.monotonic_constraint}, interaction_constraint{other.interaction_constraint}, name{std::move(other.name)},
      base_term{other.base_term}, given_terms{std::move(other.given_terms)}, split_point{other.split_point}, direction_right{other.direction_right},
      coefficient{other.coefficient}, coefficient_steps{std::move(other.coefficient_steps)},
      split_point_search_errors_sum{other.split_point_search_errors_sum}, mean_of_values{other.mean_of_values}, ineligible_boosting_steps{other.ineligible_boosting_steps},
      can_be_used_as_a_given_term{other.can_be_used_as_a_given_term}, estimated_term_importance{other.estimated_term_importance},
      min_value_in_training{other.min_value_in_training}, max_value_in_training{other.max_value_in_training},
      predictor_affiliation{std::move(other.predictor_affiliation)}, spline{std::move(other.spline)}
{
}

Term::~Term()
{
}

bool Term::equals_not_comparing_given_terms(const Term &p1, const Term &p2)
{
    if (p1.base_term != p2.base_term)
        return false;
    if (p1.spline || p2.spline)
        return p1.spline == p2.spline;
    return (is_approximately_equal(p1.split_point, p2.split_point) && p1.direction_right == p2.direction_right) || (std::isnan(p1.split_point) && std::isnan(p2.split_point));
}

bool Term::equals_given_terms(const Term &p1, const Term &p2)
{
    if (p1.given_terms.size() != p2.given_terms.size())
        return false;

    if (p1.given_terms.size() == 0)
        return true;

    bool p1_isin_p2{false};

    for (auto &p1_given_term : p1.given_terms)
    {
        for (auto &p2_given_term : p2.given_terms)
        {
            p1_isin_p2 = equals_not_comparing_given_terms(p1_given_term, p2_given_term);
            if (p1_isin_p2)
            {
                break;
            }
        }
        if (!p1_isin_p2)
            return false;
    }

    return true;
}

bool operator==(const Term &p1, const Term &p2)
{
    return Term::equals_not_comparing_given_terms(p1, p2) && Term::equals_given_terms(p1, p2);
}

void Term::estimate_split_point(const MatrixXd &X, const VectorXd &negative_gradient, const VectorXd &sample_weight, size_t bins, double v,
                                size_t min_observations_in_split, bool linear_effects_only_in_this_boosting_step,
                                double penalty_for_non_linearity, double penalty_for_interactions, double ridge_penalty,
                                double ridge_penalty_weight, bool estimate_coefficient_only, TrainingCache *cache)
{
    bool learning_rate_is_zero{is_approximately_zero(v)};
    if (learning_rate_is_zero)
    {
        make_term_ineligible();
        return;
    }

    std::unique_ptr<TrainingCache> temporary_cache;
    if (cache == nullptr)
    {
        temporary_cache = std::make_unique<TrainingCache>(X, bins);
        temporary_cache->begin_estimation(negative_gradient, sample_weight);
        cache = temporary_cache.get();
    }

    TrainingCache::Key given_terms_key;
    std::shared_ptr<const GivenTermRows> rows; // Not set if there are no given terms
    if (given_terms.size() > 0)
    {
        for (auto &given_term : given_terms)
            given_term.add_to_cache_key(given_terms_key);
        rows = cache->get_rows(given_terms_key, [&]
                               { return calculate_rows_not_zeroed_by_given_terms(X); });
    }

    const size_t number_of_rows{rows ? rows->size() : static_cast<size_t>(X.rows())};
    bool too_few_observations{number_of_rows < std::max(min_observations_in_split, static_cast<size_t>(1))};
    if (too_few_observations)
    {
        make_term_ineligible();
        return;
    }

    this->v = v;
    this->min_observations_in_split = std::max(min_observations_in_split, static_cast<size_t>(1));
    this->linear_effects_only_in_this_boosting_step = linear_effects_only_in_this_boosting_step;
    this->penalty_for_non_linearity = penalty_for_non_linearity;
    this->penalty_for_interactions = penalty_for_interactions;
    this->ridge_penalty = ridge_penalty;
    this->ridge_penalty_weight = ridge_penalty_weight;

    if (estimate_coefficient_only)
    {
        this->estimate_coefficient_only(X, rows.get(), sample_weight, *cache);
        return;
    }

    const PredictorBins &predictor_bins{cache->get_predictor_bins(base_term)};
    bool too_few_bins_for_main_effect{predictor_bins.size() <= 1 && get_interaction_level() == 0};
    if (too_few_bins_for_main_effect)
    {
        make_term_ineligible();
        return;
    }

    std::shared_ptr<const std::vector<WeightSums>> weight_sums{cache->get_weight_sums(base_term, rows.get(), given_terms_key)};
    thread_local std::vector<GradientSums> gradient_sums;
    cache->calculate_gradient_sums(base_term, rows.get(), gradient_sums);
    find_best_split_point(predictor_bins, *weight_sums, gradient_sums, *cache);
    bool linear_effect{std::isnan(split_point)};
    can_be_used_as_a_given_term = linear_effect ? predictor_bins.has_zero : true;
    prune_given_terms();
}

// The coefficient is estimated jointly with an intercept. The latter is not a part of the term, but causes values to be centered. Because values
// are linear between split points, sums over bins provide the exact solution for each split point in constant time.
void Term::find_best_split_point(const PredictorBins &bins, const std::vector<WeightSums> &weight_sums, const std::vector<GradientSums> &gradient_sums,
                                 const TrainingCache &cache)
{
    const size_t number_of_bins{bins.size()};
    split_point = NAN_DOUBLE;
    direction_right = false;
    CoefficientEstimate best_estimate;

    // Sums for a bin when the value of the term is x minus reference
    auto get_bin_sums = [&](size_t bin, double reference)
    {
        TermSums sums;
        sums.weight = weight_sums[bin].weight;
        sums.z = weight_sums[bin].x;
        sums.zz = weight_sums[bin].xx;
        sums.gradient = gradient_sums[bin].gradient;
        sums.z_gradient = gradient_sums[bin].x_gradient;
        sums.shift(bins.lower[bin] - reference);
        return sums;
    };

    bool linear_effect_is_eligible{true};
    for (auto &given_term : given_terms)
    {
        if (base_term == given_term.base_term)
            linear_effect_is_eligible = false;
    }
    if (linear_effect_is_eligible)
    {
        // Without given terms the estimate does not depend on the reference, except for the average value
        const double reference{given_terms.size() == 0 ? bins.lower[number_of_bins / 2] : 0.0};
        TermSums sums;
        for (size_t bin = 0; bin < number_of_bins; ++bin)
            sums.add(get_bin_sums(bin, reference));
        best_estimate = estimate_coefficient(sums, cache, v * calculate_penalty_factor_due_to_non_linearity_and_interactions());
        best_estimate.mean_of_values += reference;
    }

    bool non_linear_effects_are_allowed{!linear_effects_only_in_this_boosting_step && std::isless(penalty_for_non_linearity, 1.0)};
    if (non_linear_effects_are_allowed)
    {
        double total_count{0.0};
        for (auto &sums : weight_sums)
            total_count += sums.count;
        const double min_count{static_cast<double>(min_observations_in_split)};
        double best_split_point{NAN_DOUBLE};
        bool best_direction_right{false};

        split_point = bins.lower[0]; // Any finite value. The penalty factor depends on whether the term is non-linear.
        const double learning_rate{v * calculate_penalty_factor_due_to_non_linearity_and_interactions()};

        // min(x - split_point, 0)
        TermSums left_sums;
        double count{0.0};
        for (size_t bin = 1; bin < number_of_bins; ++bin)
        {
            const double candidate{bins.lower[bin]};
            if (bin > 1)
                left_sums.shift(bins.lower[bin - 1] - candidate);
            left_sums.add(get_bin_sums(bin - 1, candidate));
            count += weight_sums[bin - 1].count;
            bool is_eligible{count >= min_count && total_count - count >= min_count && weight_sums[bin].count > 0.0};
            if (!is_eligible)
                continue;
            CoefficientEstimate estimate{estimate_coefficient(left_sums, cache, learning_rate)};
            if (std::isless(estimate.error, best_estimate.error))
            {
                best_estimate = estimate;
                best_split_point = candidate;
                best_direction_right = false;
            }
        }

        // max(x - split_point, 0)
        TermSums right_sums;
        count = 0.0;
        for (size_t bin = number_of_bins - 1; bin > 0; --bin)
        {
            const double candidate{bins.upper[bin - 1]};
            if (bin < number_of_bins - 1)
                right_sums.shift(bins.upper[bin] - candidate);
            right_sums.add(get_bin_sums(bin, candidate));
            count += weight_sums[bin].count;
            bool is_eligible{count >= min_count && total_count - count >= min_count && weight_sums[bin - 1].count > 0.0};
            if (!is_eligible)
                continue;
            CoefficientEstimate estimate{estimate_coefficient(right_sums, cache, learning_rate)};
            if (std::isless(estimate.error, best_estimate.error))
            {
                best_estimate = estimate;
                best_split_point = candidate;
                best_direction_right = true;
            }
        }

        split_point = best_split_point;
        direction_right = best_direction_right;
    }

    use_estimate(best_estimate);
}

void Term::estimate_coefficient_only(const MatrixXd &X, const GivenTermRows *rows, const VectorXd &sample_weight, const TrainingCache &cache)
{
    const VectorXd values{calculate_without_interactions(X.col(base_term))};
    const VectorXd &weighted_gradient{cache.get_weighted_gradient()};
    // Improves numerical precision. Without given terms the estimate does not depend on the reference, except for the average value.
    const double reference{rows == nullptr ? values.mean() : 0.0};
    TermSums sums;
    auto add_row = [&](Eigen::Index row)
    {
        const double value{values[row] - reference};
        const double weighted_value{value * sample_weight[row]};
        sums.z += weighted_value;
        sums.zz += value * weighted_value;
        sums.z_gradient += value * weighted_gradient[row];
    };
    if (rows == nullptr)
    {
        for (Eigen::Index row = 0; row < values.size(); ++row)
            add_row(row);
    }
    else
    {
        for (int row : *rows)
            add_row(row);
    }
    CoefficientEstimate estimate{estimate_coefficient(sums, cache, v * calculate_penalty_factor_due_to_non_linearity_and_interactions())};
    estimate.mean_of_values += reference;
    use_estimate(estimate);
}

CoefficientEstimate Term::estimate_coefficient(const TermSums &sums, const TrainingCache &cache, double learning_rate)
{
    CoefficientEstimate output;
    const double mean{sums.z / cache.get_sum_weight()};
    const double centered_zz{sums.zz - mean * sums.z};
    const double centered_z_gradient{sums.z_gradient - mean * cache.get_sum_gradient()};
    bool values_vary{centered_zz > 1e-12 * sums.zz};
    if (!values_vary)
        return output;

    double denominator{centered_zz};
    if (ridge_penalty > 0.0)
        denominator += ridge_penalty * ridge_penalty_weight;
    const double coefficient{learning_rate * (centered_z_gradient / denominator)};
    if (std::isfinite(coefficient) && coefficient_adheres_to_monotonic_constraint(coefficient))
    {
        output.coefficient = coefficient;
        output.mean_of_values = mean;
        output.error = set_error_to_infinity_if_invalid(cache.get_null_error() - coefficient * (2.0 * centered_z_gradient - coefficient * centered_zz));
    }
    return output;
}

void Term::use_estimate(const CoefficientEstimate &estimate)
{
    coefficient = estimate.coefficient;
    mean_of_values = estimate.mean_of_values;
    split_point_search_errors_sum = estimate.error;
}

void Term::add_to_cache_key(TrainingCache::Key &key) const
{
    std::uint64_t split_point_bits;
    std::memcpy(&split_point_bits, &split_point, sizeof(split_point_bits));
    key.push_back(base_term);
    key.push_back(split_point_bits);
    key.push_back(direction_right ? 1 : 0);
    key.push_back(given_terms.size());
    for (auto &given_term : given_terms)
        given_term.add_to_cache_key(key);
}

GivenTermRows Term::calculate_rows_not_zeroed_by_given_terms(const MatrixXd &X) const
{
    std::vector<char> row_is_not_zeroed(X.rows(), 1);
    for (auto &given_term : given_terms)
        given_term.mark_rows_where_this_term_is_zero(X, row_is_not_zeroed);

    GivenTermRows output;
    for (Eigen::Index row = 0; row < X.rows(); ++row)
    {
        if (row_is_not_zeroed[row])
            output.push_back(static_cast<int>(row));
    }
    output.shrink_to_fit();
    return output;
}

void Term::mark_rows_where_this_term_is_zero(const MatrixXd &X, std::vector<char> &row_is_not_zeroed) const
{
    const double *x{X.col(base_term).data()};
    const double tolerance{std::numeric_limits<double>::epsilon()}; // As in is_approximately_zero
    bool linear_effect{std::isnan(split_point)};
    if (linear_effect)
    {
        for (Eigen::Index i = 0; i < X.rows(); ++i)
            row_is_not_zeroed[i] &= static_cast<char>(!(std::fabs(x[i]) <= tolerance));
    }
    else if (direction_right)
    {
        for (Eigen::Index i = 0; i < X.rows(); ++i)
            row_is_not_zeroed[i] &= static_cast<char>(x[i] - split_point > tolerance);
    }
    else
    {
        for (Eigen::Index i = 0; i < X.rows(); ++i)
            row_is_not_zeroed[i] &= static_cast<char>(x[i] - split_point < -tolerance);
    }
    for (auto &given_term : given_terms)
        given_term.mark_rows_where_this_term_is_zero(X, row_is_not_zeroed);
}

VectorXd Term::calculate(const MatrixXd &X, bool cap_to_minmax_in_training)
{
    if (spline)
    {
        VectorXd values{spline->is_interaction() ? spline->calculate(X.col(base_term), X.col(given_terms[0].base_term), cap_to_minmax_in_training)
                                                 : spline->calculate(X.col(base_term), cap_to_minmax_in_training)};
        if (cap_to_minmax_in_training)
            cap_values_to_minmax_in_training(values);
        return values;
    }

    VectorXd values{calculate_without_interactions(X.col(base_term))};

    bool has_given_terms{given_terms.size() > 0};
    if (has_given_terms)
    {
        std::vector<char> row_is_not_zeroed(X.rows(), 1);
        for (auto &given_term : given_terms)
            given_term.mark_rows_where_this_term_is_zero(X, row_is_not_zeroed);
        for (Eigen::Index i = 0; i < values.size(); ++i)
        {
            if (!row_is_not_zeroed[i])
                values[i] = 0;
        }
    }
    if (cap_to_minmax_in_training)
        cap_values_to_minmax_in_training(values);
    return values;
}

void Term::find_min_and_max_value_in_training(const MatrixXd &X)
{
    min_value_in_training = NAN_DOUBLE;
    max_value_in_training = NAN_DOUBLE;
    // Splines were fitted in one of the cross-validation folds and should not extrapolate to the other observations
    const VectorXd values{calculate(X, static_cast<bool>(spline))};
    min_value_in_training = values.minCoeff();
    max_value_in_training = values.maxCoeff();
}

void Term::cap_values_to_minmax_in_training(VectorXd &values) const
{
    // NaN means no limit. Comparing with NaN in the loop is not safe, because MSVC on ARM64 then makes all values NaN.
    const double lowest{std::isnan(min_value_in_training) ? -std::numeric_limits<double>::infinity() : min_value_in_training};
    const double highest{std::isnan(max_value_in_training) ? std::numeric_limits<double>::infinity() : max_value_in_training};
    double *data{values.data()};
    const Eigen::Index size{values.size()};
    // Without branches in order to be fast. NaN values are kept.
    for (Eigen::Index i = 0; i < size; ++i)
    {
        const double value{data[i] < lowest ? lowest : data[i]};
        data[i] = value > highest ? highest : value;
    }
}

VectorXd Term::calculate_without_interactions(const Ref<const VectorXd> &x)
{
    VectorXd values;

    bool linear_effect{std::isnan(split_point)};
    if (linear_effect)
        values = x;
    else
    {
        if (direction_right)
            values = (x.array() - split_point).array().max(0);
        else
            values = (x.array() - split_point).array().min(0);
    }

    return values;
}

void Term::make_term_ineligible()
{
    coefficient = 0;
    split_point_search_errors_sum = std::numeric_limits<double>::infinity();
    ineligible_boosting_steps = std::numeric_limits<size_t>::max();
}

double Term::calculate_penalty_factor_due_to_non_linearity_and_interactions()
{
    double penalty_factor{1.0};
    bool is_non_linear{!std::isnan(split_point)};
    bool has_interactions{get_interaction_level() > 0};
    if (is_non_linear)
        penalty_factor *= (1.0 - penalty_for_non_linearity);
    if (has_interactions)
        penalty_factor *= (1.0 - penalty_for_interactions);
    return penalty_factor;
}

bool Term::coefficient_adheres_to_monotonic_constraint(double coefficient)
{
    bool coefficient_does_not_adhere_to_increasing_monotonic_constraint{monotonic_constraint > 0 && std::isless(coefficient, 0.0)};
    bool coefficient_does_not_adhere_to_decreasing_monotonic_constraint{monotonic_constraint < 0 && std::isgreater(coefficient, 0.0)};

    bool coefficient_adheres{true};
    if (coefficient_does_not_adhere_to_increasing_monotonic_constraint || coefficient_does_not_adhere_to_decreasing_monotonic_constraint)
        coefficient_adheres = false;

    return coefficient_adheres;
}

void Term::prune_given_terms()
{
    std::vector<size_t> given_term_index_to_keep;
    given_term_index_to_keep.reserve(given_terms.size());
    for (size_t i = 0; i < given_terms.size(); ++i)
    {
        bool keep_given_term{true};
        bool base_term_is_equal{base_term == given_terms[i].base_term};
        bool removing_given_term_with_same_base_term_and_direction{base_term_is_equal && direction_right == given_terms[i].direction_right};
        bool removing_linear_given_term{base_term_is_equal && !std::isfinite(given_terms[i].split_point)};
        if (removing_given_term_with_same_base_term_and_direction)
        {
            keep_given_term = false;
        }
        else if (removing_linear_given_term)
        {
            keep_given_term = false;
        }
        if (keep_given_term)
            given_term_index_to_keep.push_back(i);
    }
    bool at_least_one_given_predictors_to_remove{given_term_index_to_keep.size() < given_terms.size()};
    if (at_least_one_given_predictors_to_remove)
    {
        std::vector<Term> new_given_terms;
        new_given_terms.reserve(given_term_index_to_keep.size());
        for (auto &given_term_index : given_term_index_to_keep)
        {
            new_given_terms.push_back(given_terms[given_term_index]);
        }
        given_terms = std::move(new_given_terms);
    }
}

void Term::cleanup_when_this_term_was_added_as_a_given_term()
{
    coefficient_steps.resize(0);
}

VectorXd Term::calculate_contribution_to_linear_predictor(const MatrixXd &X, bool cap_to_minmax_in_training)
{
    VectorXd values{calculate(X, cap_to_minmax_in_training)};
    values *= coefficient;

    return values;
}

size_t Term::get_interaction_level()
{
    size_t interaction_level{0};
    for (size_t i = 0; i < given_terms.size(); ++i)
    {
        bool predictor_is_already_counted{given_terms[i].base_term == base_term};
        for (size_t j = 0; j < i && !predictor_is_already_counted; ++j)
            predictor_is_already_counted = given_terms[j].base_term == given_terms[i].base_term;
        if (!predictor_is_already_counted)
            ++interaction_level;
    }

    return interaction_level;
}

bool Term::get_can_be_used_as_a_given_term()
{
    return can_be_used_as_a_given_term;
}

void Term::set_monotonic_constraint(int constraint)
{
    monotonic_constraint = constraint;
}

int Term::get_monotonic_constraint()
{
    return monotonic_constraint;
}

InteractionConstraintsTest Term::test_interaction_constraints(const std::vector<size_t> &legal_interaction_combination)
{
    InteractionConstraintsTest interaction_constraints_test;
    interaction_constraints_test.term_adheres_to_combination = true;
    interaction_constraints_test.at_least_one_term_found_in_combination = false;

    std::vector<size_t> unique_base_terms_used_in_this_term{get_unique_base_terms_used_in_this_term()};
    for (auto &base_term : unique_base_terms_used_in_this_term)
    {
        bool base_term_not_found{std::find(legal_interaction_combination.begin(), legal_interaction_combination.end(), base_term) == legal_interaction_combination.end()};
        if (base_term_not_found)
        {
            interaction_constraints_test.term_adheres_to_combination = false;
        }
        else
        {
            interaction_constraints_test.at_least_one_term_found_in_combination = true;
        }
    }

    return interaction_constraints_test;
}

std::vector<size_t> Term::get_unique_base_terms_used_in_this_term()
{
    std::vector<size_t> terms_used;
    terms_used.reserve(1 + given_terms.size());
    terms_used.push_back(base_term);
    for (auto &given_term : given_terms)
    {
        terms_used.push_back(given_term.base_term);
    }
    terms_used = remove_duplicate_elements_from_vector(terms_used);
    return terms_used;
}

double Term::get_estimated_term_importance()
{
    return estimated_term_importance;
}

bool Term::term_uses_just_these_predictors(const std::vector<size_t> &predictor_indexes)
{
    std::vector<size_t> predictor_indexes_used_by_this_term;
    predictor_indexes_used_by_this_term.push_back(base_term);
    for (auto &given_term : given_terms)
    {
        predictor_indexes_used_by_this_term.push_back(given_term.base_term);
    }
    std::set<size_t> unique_predictor_indexes_used_by_this_term{get_unique_integers(predictor_indexes_used_by_this_term)};
    std::set<size_t> unique_predictor_indexes{get_unique_integers(predictor_indexes)};
    bool only_predictor_indexes_are_used{unique_predictor_indexes_used_by_this_term == unique_predictor_indexes};
    return only_predictor_indexes_are_used;
}

std::vector<size_t> create_term_indexes(std::vector<Term> &terms)
{
    std::vector<size_t> term_indexes;
    term_indexes.reserve(terms.size());
    for (size_t i = 0; i < terms.size(); ++i)
    {
        bool term_is_eligible{terms[i].ineligible_boosting_steps == 0};
        if (term_is_eligible)
            term_indexes.push_back(i);
    }
    term_indexes.shrink_to_fit();
    return term_indexes;
}
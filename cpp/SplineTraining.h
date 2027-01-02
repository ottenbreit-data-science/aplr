#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include "APLRRegressor.h"
#include "Spline.h"

// Boosting steps when term_type is "spline". As for other terms, each boosting step fits candidates to the working residuals and adds
// a part of the best one to the model. The candidates are a smoothing spline for each predictor and tensor product splines for pairs of
// predictors. They have few degrees of freedom, so that the number of boosting steps determines how flexible the effects become.

const size_t TENSOR_SPLINE_MAX_BINS{50};
const size_t MONOTONIC_SPLINE_MAX_KNOTS{30};
const size_t INTERACTION_SCREENING_BINS{8};
const size_t INTERACTION_SCREENINGS_BETWEEN_FULL_SCREENINGS{10}; // The others only include the best pairs from the previous full screening
const size_t INTERACTION_SCREENING_MAX_PAIRS_BETWEEN_FULL_SCREENINGS{200};
const double INTERACTION_SCREENING_MAX_OPERATIONS{2e9};
const double SPLINE_MIN_RELATIVE_WEIGHT{1e-9};
const Index ROWS_PER_TASK_WHEN_UPDATING_LINEAR_PREDICTOR{5000};
const Index MAX_VALUES_WHEN_STORING_POSITIONS{1000000}; // Number of observations multiplied by the number of predictors

// The nearest bin for each value
template <typename Bin>
std::vector<Bin> find_bins(const VectorXd &bins, const VectorXd &x)
{
    std::vector<Bin> output(x.size());
    for (Index row = 0; row < x.size(); ++row)
    {
        const double value{x[row]};
        const Index above{static_cast<Index>(std::upper_bound(bins.data(), bins.data() + bins.size(), value) - bins.data())};
        const bool lower_bin_is_nearest{above == bins.size() || (above > 0 && value - bins[above - 1] <= bins[above] - value)};
        output[row] = static_cast<Bin>(lower_bin_is_nearest ? above - 1 : above);
    }
    return output;
}

struct SplinePosition
{
    std::uint16_t interval;
    float share; // Distance from the knot to the left divided by the distance between the knots
};

// What is stored about a predictor for each observation in a fold. This is most of the memory that is used, so positions relative to the
// knots are only stored when there are few observations. Otherwise, they are calculated for the spline that is updated in a boosting step.
struct SplineRows
{
    std::vector<std::uint16_t> main_bin;
    std::vector<std::uint8_t> margin_bin; // For interactions
    // Empty until they are needed
    std::vector<SplinePosition> main_position, margin_position;
    VectorXd transformed; // Values of a transformed predictor, which are slow to calculate
};

// Finds positions relative to the knots. Uses the bins to avoid searching among all of the knots.
class SplinePositionFinder
{
private:
    const double *knots{nullptr};
    Index last_interval{0};
    std::vector<std::uint16_t> lowest_interval; // For values in each bin
    Index steps{0};                             // How many intervals above the lowest one a value can be

public:
    SplinePositionFinder() {}

    // The knots must exist for as long as this object is used
    SplinePositionFinder(const VectorXd &bins, const VectorXd &knots) : knots{knots.data()}, last_interval{knots.size() - 2}, lowest_interval(bins.size())
    {
        auto find_interval = [&](double value)
        { return std::min(std::max<Index>(std::upper_bound(knots.data(), knots.data() + knots.size(), value) - knots.data() - 1, 0), last_interval); };
        for (Index bin = 0; bin < bins.size(); ++bin)
        {
            // Values in a bin are between the nearest bins
            const Index lowest{bin > 0 ? find_interval(bins[bin - 1]) : 0};
            const Index highest{bin + 1 < bins.size() ? find_interval(bins[bin + 1]) : last_interval};
            lowest_interval[bin] = static_cast<std::uint16_t>(lowest);
            steps = std::max(steps, highest - lowest);
        }
    }

    SplinePosition find(size_t bin, double value) const
    {
        Index i{lowest_interval[bin]};
        for (Index step = 0; step < steps; ++step)
            i += static_cast<Index>((i < last_interval) & (value >= knots[i + 1]));
        return {static_cast<std::uint16_t>(i), static_cast<float>((value - knots[i]) / (knots[i + 1] - knots[i]))};
    }
};

// Weights for the values and second derivatives at the knots to the left and right of an observation. See SplinePositions.
struct SplineWeights
{
    double value_left, value_right, curvature_left, curvature_right;

    SplineWeights(double share, double distance_between_knots)
    {
        const double squared{distance_between_knots * distance_between_knots / 6.0};
        value_left = 1.0 - share;
        value_right = share;
        if (share < 0.0)
        {
            curvature_left = -2.0 * share * squared;
            curvature_right = -share * squared;
        }
        else if (share > 1.0)
        {
            curvature_left = (share - 1.0) * squared;
            curvature_right = 2.0 * (share - 1.0) * squared;
        }
        else
        {
            curvature_left = (value_left * value_left - 1.0) * value_left * squared;
            curvature_right = (share * share - 1.0) * share * squared;
        }
    }
};

// Something that can be updated in a boosting step
struct SplineCandidate
{
    size_t predictor{0};
    size_t other_predictor{0};
    bool is_interaction{false};
    bool is_linear{false};     // The values are then the slope and the intercept. Otherwise they are the values at the knots.
    bool is_prespecified{false}; // Interactions that are considered without screening, because the predictors cannot have main effects
    // For fitting
    std::unique_ptr<SmoothingSplineSolver> main_effect_solver;
    double penalty{0.0};
    // Only knots with observations in the fold are used when fitting main effects. The spline is then expressed with all of the knots.
    std::vector<Index> used_knots;
    VectorXd used_knot_values;
    VectorXd used_weights;               // Relative weights that the solver was last factorized for
    std::vector<Index> interval_of_knot; // For each knot, the used knot to the left
    std::vector<double> share_of_knot;   // See SplineRows
    TensorSplineSolver tensor_solver; // For interactions, and for main effects with a monotonic constraint
    // Monotonic constraints on the predictors, if they apply to this candidate
    int monotonic_constraint{0}, other_monotonic_constraint{0};
    ActiveConstraints active_constraints;
    bool must_be_made_monotonic{false}; // The latest fit is not final
    double max_score{0.0};              // The score cannot become higher than this
    MatrixXd response, bin_weights;     // In each bin, for the latest fit of a tensor product
    double quadratic{0.0};
    // The latest fit
    MatrixXd values;
    MatrixXd second_derivatives; // Only for main effects without a monotonic constraint
    double step{0.0};
    double score{0.0};             // How much a quadratic approximation of the loss is reduced
    // The sum of all updates
    MatrixXd model_values;
    MatrixXd best_model_values; // In the best boosting step so far
    bool has_changed_since_best{false};
    bool is_in_model{false};
};

// The state of the boosting of splines in a cross-validation fold
struct SplineBoostingState
{
    bool interactions_are_allowed{false};
    bool weights_are_constant{false};
    double weight_without_effect{0.0}; // Relative weight of one observation. Shrinks effects that very few observations determine.
    std::vector<SplineRows> rows, rows_validation; // For each predictor
    std::vector<SplinePositionFinder> main_positions, margin_positions;
    std::vector<std::vector<unsigned char>> screening_bins;
    std::vector<char> is_usable;                                       // For each predictor
    std::map<std::pair<size_t, size_t>, bool> pairs_of_two_values;     // Whether there are enough observations. Only for pairs that were considered.
    std::vector<std::pair<size_t, size_t>> all_pairs, promising_pairs;
    std::vector<std::unique_ptr<SplineCandidate>> candidates;
    std::map<std::pair<size_t, size_t>, size_t> interaction_candidates; // Indexes in candidates
    std::vector<size_t> active;                                         // Candidates that are fitted in the current boosting step
    std::vector<SplineCandidate *> changed_since_best;
    size_t terms_in_model{0}, interactions_in_model{0}, screenings{0};
    bool only_terms_in_model_are_eligible{false}; // Because max_terms has been reached
    bool allowed_effects_have_changed{false};
    // For returning to the best boosting step
    bool save_best_linear_predictor{false};
    double best_intercept{0.0};
    VectorXd best_linear_predictor, best_linear_predictor_validation;
    double weight_sum{0.0}, mean_response{0.0};
    ArrayXd weights, weighted_response; // The response is centered since the intercept is updated separately
    double best_error{std::numeric_limits<double>::infinity()};
};

inline void choose_used_knots(SplineCandidate &candidate, const VectorXd &knots, const VectorXd &knot_weights)
{
    for (Index k = 0; k < knots.size(); ++k)
        if (knot_weights[k] > 0.0)
            candidate.used_knots.push_back(k);
    const Index used{static_cast<Index>(candidate.used_knots.size())};
    candidate.used_weights = VectorXd::Zero(std::max<Index>(used, 1));
    if (used < 2)
        return;
    candidate.used_knot_values.resize(used);
    for (Index k = 0; k < used; ++k)
        candidate.used_knot_values[k] = knots[candidate.used_knots[k]];
    Index left{0};
    for (Index k = 0; k < knots.size(); ++k)
    {
        while (left < used - 2 && candidate.used_knots[left + 1] <= k)
            ++left;
        candidate.interval_of_knot.push_back(left);
        candidate.share_of_knot.push_back((knots[k] - candidate.used_knot_values[left]) / (candidate.used_knot_values[left + 1] - candidate.used_knot_values[left]));
    }
}

template <typename Function>
void APLRRegressor::run_in_parallel(size_t number_of_tasks, bool can_use_threads, const Function &function)
{
    if (!thread_pool || !can_use_threads || number_of_tasks < 2)
    {
        for (size_t i = 0; i < number_of_tasks; ++i)
            function(i);
        return;
    }
    std::atomic<size_t> next_task{0};
    auto work = [&]()
    {
        for (size_t i = next_task++; i < number_of_tasks; i = next_task++)
            function(i);
    };
    // This thread also works, because it takes time before the others start
    std::vector<std::future<void>> workers;
    for (size_t worker = 1; worker < std::min(cores_to_use, number_of_tasks); ++worker)
        workers.push_back(thread_pool->enqueue(work));
    std::exception_ptr exception;
    try
    {
        work();
    }
    catch (...)
    {
        exception = std::current_exception();
    }
    for (auto &worker : workers)
        worker.wait(); // All must finish before an exception from any of them can be thrown
    if (exception)
        std::rethrow_exception(exception);
    for (auto &worker : workers)
        worker.get();
}

void APLRRegressor::create_spline_predictors(const MatrixXd &X, const VectorXd &sample_weight, const std::vector<int> &monotonic_constraints)
{
    spline_predictors = std::vector<SplinePredictor>(X.cols());
    const size_t max_bins{std::min<size_t>(std::max<size_t>(bins, 2), std::numeric_limits<std::uint16_t>::max())};
    run_in_parallel(spline_predictors.size(), true, [&](size_t i)
                    {
        SplinePredictor &predictor{spline_predictors[i]};
        predictor.scale = SplineScale(X.col(i));
        const VectorXd x{predictor.scale.transform(X.col(i))};
        const SplineBins main_bins(x, sample_weight, max_bins);
        predictor.knots = main_bins.mean_value;
        predictor.min_value = X.col(i).minCoeff();
        predictor.max_value = X.col(i).maxCoeff();
        if (!predictor.can_be_used())
            return;
        const double lowest{x.minCoeff()}, highest{x.maxCoeff()};
        if (!monotonic_constraints.empty() && monotonic_constraints[i] != 0)
        {
            predictor.monotonic_constraint = monotonic_constraints[i];
            predictor.monotonic_margin = TensorMargin(predictor.knots, MONOTONIC_SPLINE_MAX_KNOTS, lowest, highest);
        }
        if (max_interaction_level == 0)
            return;
        predictor.margin = TensorMargin(SplineBins(x, sample_weight, TENSOR_SPLINE_MAX_BINS).mean_value, interaction_knots, lowest, highest);
        predictor.screening_bins = SplineBins(x, sample_weight, INTERACTION_SCREENING_BINS).mean_value; });
}

// Updates the negative gradient and the Hessian of the loss with respect to the linear predictor
void APLRRegressor::update_gradient_and_hessian_for_splines()
{
    if (loss_function == "binomial" && link_function == "logit")
    {
        neg_gradient_current = y_train - predictions_current;
        hessian_current = (predictions_current.array() * (1.0 - predictions_current.array())).max(1e-4);
        return;
    }
    update_gradient_and_errors();
    if (skip_hessian)
        hessian_current = VectorXd::Ones(y_train.size());
}

// As in APLR, there are no constraints on interactions between predictors that are not in any legal combination
bool APLRRegressor::interaction_is_allowed(size_t predictor_index, size_t other_predictor_index)
{
    bool is_constrained{false};
    for (auto &combination : interaction_constraints)
    {
        const bool contains_first{std::find(combination.begin(), combination.end(), predictor_index) != combination.end()};
        const bool contains_second{std::find(combination.begin(), combination.end(), other_predictor_index) != combination.end()};
        if (contains_first && contains_second)
            return true;
        is_constrained = is_constrained || contains_first || contains_second;
    }
    return !is_constrained;
}

// Averages the working response in a grid of the two predictors. The score is how much of the variation between the cells that is not
// explained by adding an effect of each predictor, minus what is expected if there is no interaction.
std::vector<double> APLRRegressor::screen_interactions(const std::vector<std::pair<size_t, size_t>> &pairs, const std::vector<std::vector<unsigned char>> &screening_bins)
{
    // Uses fewer observations if there are extremely many pairs. The order of observations could be related to the response.
    const size_t rows{static_cast<size_t>(y_train.size())};
    std::vector<int> rows_used(rows);
    std::iota(rows_used.begin(), rows_used.end(), 0);
    const size_t max_rows{std::max<size_t>(2000, static_cast<size_t>(INTERACTION_SCREENING_MAX_OPERATIONS / std::max<double>(static_cast<double>(pairs.size()), 1.0)))};
    if (rows > max_rows)
    {
        std::mt19937 mersenne{static_cast<std::mt19937::result_type>(random_state)};
        std::shuffle(rows_used.begin(), rows_used.end(), mersenne);
        rows_used.resize(max_rows);
        std::sort(rows_used.begin(), rows_used.end());
    }
    std::vector<double> weights(rows_used.size()), weighted_response(rows_used.size());
    double variance{0.0};
    for (size_t k = 0; k < rows_used.size(); ++k)
    {
        const int row{rows_used[k]};
        weights[k] = sample_weight_train[row] * hessian_current[row];
        weighted_response[k] = sample_weight_train[row] * neg_gradient_current[row];
        if (weights[k] > 0.0)
            variance += weighted_response[k] * weighted_response[k] / weights[k];
    }
    variance /= static_cast<double>(rows_used.size());

    std::vector<double> scores(pairs.size(), 0.0);
    run_in_parallel(pairs.size(), true, [&](size_t pair)
                    {
        const std::vector<unsigned char> &first{screening_bins[pairs[pair].first]};
        const std::vector<unsigned char> &second{screening_bins[pairs[pair].second]};
        const int cells{static_cast<int>(INTERACTION_SCREENING_BINS)};
        double w[INTERACTION_SCREENING_BINS * INTERACTION_SCREENING_BINS] = {};
        double r[INTERACTION_SCREENING_BINS * INTERACTION_SCREENING_BINS] = {};
        for (size_t k = 0; k < rows_used.size(); ++k)
        {
            const int cell{first[rows_used[k]] * cells + second[rows_used[k]]};
            w[cell] += weights[k];
            r[cell] += weighted_response[k];
        }
        double w1[INTERACTION_SCREENING_BINS] = {}, w2[INTERACTION_SCREENING_BINS] = {}, effect1[INTERACTION_SCREENING_BINS] = {}, effect2[INTERACTION_SCREENING_BINS] = {};
        int used{0}, used1{0}, used2{0};
        for (int i = 0; i < cells; ++i)
            for (int j = 0; j < cells; ++j)
            {
                w1[i] += w[i * cells + j];
                w2[j] += w[i * cells + j];
                used += w[i * cells + j] > 0.0;
            }
        for (int i = 0; i < cells; ++i)
        {
            used1 += w1[i] > 0.0;
            used2 += w2[i] > 0.0;
        }
        const int degrees_of_freedom{used - used1 - used2 + 1};
        if (degrees_of_freedom <= 0)
            return;
        for (int iteration = 0; iteration < 5; ++iteration)
        {
            for (int i = 0; i < cells; ++i)
            {
                double sum{0.0};
                for (int j = 0; j < cells; ++j)
                    sum += r[i * cells + j] - w[i * cells + j] * effect2[j];
                effect1[i] = w1[i] > 0.0 ? sum / w1[i] : 0.0;
            }
            for (int j = 0; j < cells; ++j)
            {
                double sum{0.0};
                for (int i = 0; i < cells; ++i)
                    sum += r[i * cells + j] - w[i * cells + j] * effect1[i];
                effect2[j] = w2[j] > 0.0 ? sum / w2[j] : 0.0;
            }
        }
        double explained_by_interaction{0.0};
        for (int i = 0; i < cells; ++i)
            for (int j = 0; j < cells; ++j)
                if (w[i * cells + j] > 0.0)
                {
                    const double unexplained{r[i * cells + j] / w[i * cells + j] - effect1[i] - effect2[j]};
                    explained_by_interaction += w[i * cells + j] * unexplained * unexplained;
                }
        scores[pair] = explained_by_interaction - degrees_of_freedom * variance; });
    return scores;
}

// A predictor with two values can only be used if there are enough observations with each value. The same applies to each of the four
// combinations of two such predictors, because their interaction only depends on the combination with the fewest observations.
bool APLRRegressor::combinations_have_enough_observations(size_t i, size_t j)
{
    SplineBoostingState &state{*spline_boosting};
    const size_t rows{static_cast<size_t>(y_train.size())};
    const double min_observations{std::max(predictor_min_observations_in_split[i], predictor_min_observations_in_split[j])};
    double observations[4] = {};
    for (size_t row = 0; row < rows; ++row)
        if (sample_weight_train[row] > 0.0)
            ++observations[state.rows[i].main_bin[row] * 2 + state.rows[j].main_bin[row]];
    if (i == j)
        return std::min(observations[0], observations[3]) >= min_observations;
    return *std::min_element(observations, observations + 4) >= min_observations;
}

bool APLRRegressor::spline_interaction_is_usable(const std::pair<size_t, size_t> &pair)
{
    SplineBoostingState &state{*spline_boosting};
    if (spline_predictors[pair.first].knots.size() > 2 || spline_predictors[pair.second].knots.size() > 2)
        return true;
    const auto existing = state.pairs_of_two_values.find(pair);
    if (existing != state.pairs_of_two_values.end())
        return existing->second;
    return state.pairs_of_two_values[pair] = combinations_have_enough_observations(pair.first, pair.second);
}

// Predictors have the same role in an interaction, so predictor specific values are averaged (geometrically). The interaction is therefore
// not used if the learning rate of any of them is zero.
double APLRRegressor::calculate_spline_learning_rate(const SplineCandidate &candidate)
{
    auto calculate_for_predictor = [&](size_t predictor)
    {
        const bool is_non_linear{!candidate.is_linear && spline_predictors[predictor].knots.size() > 2};
        return predictor_learning_rates[predictor] * (is_non_linear ? 1.0 - predictor_penalties_for_non_linearity[predictor] : 1.0) *
               (candidate.is_interaction ? 1.0 - predictor_penalties_for_interactions[predictor] : 1.0);
    };
    const double first{calculate_for_predictor(candidate.predictor)};
    const double second{calculate_for_predictor(candidate.other_predictor)};
    return first == second ? first : std::sqrt(first * second);
}

bool APLRRegressor::spline_is_allowed_in_this_boosting_step(const SplineCandidate &candidate)
{
    if (linear_effects_only_in_this_boosting_step)
        return candidate.is_linear || (!candidate.is_interaction && spline_predictors[candidate.predictor].knots.size() == 2);
    return !(candidate.is_interaction && non_linear_effects_allowed_in_this_boosting_step);
}

// Does nothing if the learning rate is zero
void APLRRegressor::add_spline_candidate(SplineCandidate &&candidate)
{
    SplineBoostingState &state{*spline_boosting};
    if (is_approximately_zero(calculate_spline_learning_rate(candidate)))
        return;
    if (!candidate.is_interaction || !monotonic_constraints_ignore_interactions)
    {
        candidate.monotonic_constraint = spline_predictors[candidate.predictor].monotonic_constraint;
        candidate.other_monotonic_constraint = candidate.is_interaction ? spline_predictors[candidate.other_predictor].monotonic_constraint : 0;
    }
    if (candidate.is_interaction)
        state.interaction_candidates[{candidate.predictor, candidate.other_predictor}] = state.candidates.size();
    state.candidates.push_back(std::make_unique<SplineCandidate>(std::move(candidate)));
}

VectorXd APLRRegressor::get_transformed_predictor(size_t predictor_index, const MatrixXd &X, const std::vector<size_t> &row_indexes)
{
    const SplineScale &scale{spline_predictors[predictor_index].scale};
    const double *x{X.col(predictor_index).data()};
    VectorXd output(row_indexes.size());
    for (size_t row = 0; row < row_indexes.size(); ++row)
        output[row] = scale.transform(x[row_indexes[row]]);
    return output;
}

// Linear effects are included in splines, so they are only needed separately if non-linear effects are penalized or initially not allowed
bool APLRRegressor::linear_effect_is_needed(size_t predictor_index)
{
    return spline_predictors[predictor_index].knots.size() > 2 && (num_first_steps_with_linear_effects_only > 0 || predictor_penalties_for_non_linearity[predictor_index] > 0.0);
}

// Copies of the predictors use much memory, so splines normally only use the original data
bool APLRRegressor::copies_of_predictors_are_needed()
{
    if (term_type != "spline" || loss_function == "group_mse_cycle")
        return true;
    for (size_t i = 0; i < spline_predictors.size(); ++i)
        if (linear_effect_is_needed(i))
            return true;
    return false;
}

void APLRRegressor::begin_spline_boosting(const MatrixXd &X)
{
    spline_boosting = std::make_shared<SplineBoostingState>();
    SplineBoostingState &state{*spline_boosting};
    const size_t predictors{spline_predictors.size()};
    state.interactions_are_allowed = max_interaction_level > 0 && max_interactions > 0 && std::isless(penalty_for_interactions, 1.0);
    state.weights_are_constant = skip_hessian && loss_function != "binomial";
    state.weight_without_effect = 1.0 / static_cast<double>(y_train.size());
    state.rows.resize(predictors);
    state.rows_validation.resize(predictors);
    state.main_positions.resize(predictors);
    state.margin_positions.resize(predictors);
    state.screening_bins.resize(predictors);
    state.is_usable.resize(predictors);
    run_in_parallel(predictors, true, [&](size_t i)
                    {
        const SplinePredictor &predictor{spline_predictors[i]};
        if (!predictor.can_be_used())
            return;
        state.main_positions[i] = SplinePositionFinder(predictor.knots, predictor.main_effect_knots());
        if (state.interactions_are_allowed)
            state.margin_positions[i] = SplinePositionFinder(predictor.margin.bins, predictor.margin.knots);
        for (const bool is_validation : {false, true})
        {
            SplineRows &rows{(is_validation ? state.rows_validation : state.rows)[i]};
            const VectorXd x{get_transformed_predictor(i, X, is_validation ? validation_indexes : train_indexes)};
            rows.main_bin = find_bins<std::uint16_t>(predictor.knots, x);
            if (!state.interactions_are_allowed)
                continue;
            rows.margin_bin = find_bins<std::uint8_t>(predictor.margin.bins, x);
            if (!is_validation)
                state.screening_bins[i] = find_bins<unsigned char>(predictor.screening_bins, x);
        } });

    run_in_parallel(predictors, true, [&](size_t i)
                    { state.is_usable[i] = spline_predictors[i].can_be_used() && (spline_predictors[i].knots.size() > 2 || combinations_have_enough_observations(i, i)); });
    if (state.interactions_are_allowed)
        for (size_t i = 0; i < predictors; ++i)
            for (size_t j = i + 1; j < predictors; ++j)
            {
                SplineCandidate interaction;
                interaction.predictor = i;
                interaction.other_predictor = j;
                interaction.is_interaction = true;
                if (!state.is_usable[i] || !state.is_usable[j] || !interaction_is_allowed(i, j) || is_approximately_zero(calculate_spline_learning_rate(interaction)))
                    continue;
                interaction.is_prespecified = std::binary_search(interactions_without_main_effects.begin(), interactions_without_main_effects.end(), std::make_pair(i, j));
                if (!interaction.is_prespecified)
                    state.all_pairs.push_back({i, j});
                else if (spline_interaction_is_usable({i, j}))
                    add_spline_candidate(std::move(interaction));
            }

    for (size_t i = 0; i < predictors; ++i)
    {
        if (!state.is_usable[i] || main_effect_is_excluded[i])
            continue;
        SplineCandidate candidate;
        candidate.predictor = candidate.other_predictor = i;
        add_spline_candidate(std::move(candidate));
        if (!linear_effect_is_needed(i))
            continue;
        SplineCandidate linear_effect;
        linear_effect.predictor = linear_effect.other_predictor = i;
        linear_effect.is_linear = true;
        add_spline_candidate(std::move(linear_effect));
    }
}

void APLRRegressor::fit_linear_effect(SplineCandidate &candidate)
{
    SplineBoostingState &state{*spline_boosting};
    const auto x = X_train.col(candidate.predictor).array();
    const double mean{(x * state.weights).sum() / state.weight_sum};
    const double sum_of_squares{((x - mean).square() * state.weights).sum()};
    const double sum_of_products{((x - mean) * state.weighted_response).sum()};
    candidate.score = 0.0;
    if (!(sum_of_squares > 1e-12 * (x.square() * state.weights).sum()))
        return;
    candidate.step = calculate_spline_learning_rate(candidate);
    double slope{sum_of_products / sum_of_squares};
    if (candidate.monotonic_constraint != 0)
    {
        // Zero is the limit for the slope in the model after the update
        const double limit{candidate.model_values.size() > 0 ? -candidate.model_values(0, 0) / candidate.step : 0.0};
        slope = candidate.monotonic_constraint > 0 ? std::max(slope, limit) : std::min(slope, limit);
    }
    candidate.values.resize(2, 1);
    candidate.values << slope, -slope * mean;
    candidate.score = candidate.step * slope * (2.0 * sum_of_products - candidate.step * slope * sum_of_squares);
}

void APLRRegressor::fit_spline_main_effect(SplineCandidate &candidate)
{
    SplineBoostingState &state{*spline_boosting};
    const size_t rows{static_cast<size_t>(y_train.size())};
    const VectorXd &knots{spline_predictors[candidate.predictor].knots};
    const std::vector<std::uint16_t> &bin{state.rows[candidate.predictor].main_bin};
    const Index size{knots.size()};
    const bool is_first_fit{candidate.used_weights.size() == 0};
    const bool update_weights{is_first_fit || !state.weights_are_constant};
    VectorXd response{VectorXd::Zero(size)};
    VectorXd sums;
    if (update_weights)
    {
        sums = VectorXd::Zero(size);
        for (size_t row = 0; row < rows; ++row)
        {
            sums[bin[row]] += state.weights[row];
            response[bin[row]] += state.weighted_response[row];
        }
    }
    else
        for (size_t row = 0; row < rows; ++row)
            response[bin[row]] += state.weighted_response[row];
    if (is_first_fit)
        choose_used_knots(candidate, knots, sums);
    const Index used{static_cast<Index>(candidate.used_knots.size())};
    candidate.score = 0.0;
    if (used < 2)
        return;
    VectorXd used_response(used);
    for (Index k = 0; k < used; ++k)
        used_response[k] = response[candidate.used_knots[k]] / state.weight_sum;
    VectorXd &w{candidate.used_weights};
    if (update_weights)
    {
        w.resize(used);
        for (Index k = 0; k < used; ++k)
            w[k] = std::max(sums[candidate.used_knots[k]] / state.weight_sum, SPLINE_MIN_RELATIVE_WEIGHT / static_cast<double>(size));
    }
    const double shrinkage{used == 2 ? state.weight_without_effect : 0.0}; // Smoothing is enough when there are more knots
    VectorXd fitted{(used_response.array() / (w.array() + shrinkage)).matrix()};
    VectorXd curvature{VectorXd::Zero(used)};
    if (used >= 3)
    {
        if (is_first_fit)
        {
            candidate.main_effect_solver = std::make_unique<SmoothingSplineSolver>(candidate.used_knot_values);
            SmoothingSplineSolver &solver{*candidate.main_effect_solver};
            candidate.penalty = find_spline_penalty(spline_degrees_of_freedom_used + 1.0, [&](double penalty)
                                                    {
                solver.factorize(w, penalty);
                return solver.calculate_degrees_of_freedom(penalty); });
        }
        SmoothingSplineSolver &solver{*candidate.main_effect_solver};
        if (update_weights)
            solver.factorize(w, candidate.penalty);
        solver.solve(fitted, w, candidate.penalty);
        fitted = solver.fitted;
        curvature = solver.second_derivatives;
    }
    candidate.values.resize(size, 1);
    candidate.second_derivatives.resize(size, 1);
    for (Index k = 0; k < size; ++k)
    {
        const Index left{candidate.interval_of_knot[k]};
        const double share{candidate.share_of_knot[k]};
        const SplineWeights a(share, candidate.used_knot_values[left + 1] - candidate.used_knot_values[left]);
        candidate.values(k, 0) = a.value_left * fitted[left] + a.value_right * fitted[left + 1] + a.curvature_left * curvature[left] + a.curvature_right * curvature[left + 1];
        candidate.second_derivatives(k, 0) = share < 0.0 || share > 1.0 ? 0.0 : (1.0 - share) * curvature[left] + share * curvature[left + 1];
    }
    candidate.step = calculate_spline_learning_rate(candidate);
    const double linear{state.weight_sum * used_response.dot(fitted)};
    const double quadratic{state.weight_sum * (w.array() * fitted.array().square()).sum()};
    candidate.score = candidate.step * (2.0 * linear - candidate.step * quadratic);
}

// Main effects with a monotonic constraint are fitted as tensor products with a constant
std::pair<const TensorMargin &, const TensorMargin &> APLRRegressor::get_tensor_margins(const SplineCandidate &candidate)
{
    static const TensorMargin constant_margin{TensorMargin::constant()};
    const SplinePredictor &predictor{spline_predictors[candidate.predictor]};
    if (candidate.is_interaction)
        return {predictor.margin, spline_predictors[candidate.other_predictor].margin};
    return {predictor.monotonic_margin, constant_margin};
}

void APLRRegressor::calculate_tensor_spline_step_and_score(SplineCandidate &candidate)
{
    const auto margins = get_tensor_margins(candidate);
    const MatrixXd fitted{margins.first.basis * candidate.values * margins.second.basis.transpose()};
    const double assumed_quadratic{(candidate.tensor_solver.weights.array() * fitted.array().square()).sum()};
    // The solver uses the weights from when the candidate was created. This adjusts the size of the step to the current weights.
    const double quadratic{candidate.bin_weights.size() > 0 ? (candidate.bin_weights.array() * fitted.array().square()).sum() : assumed_quadratic};
    const double adjustment{quadratic > 0.0 ? std::min(assumed_quadratic / quadratic, 10.0) : 1.0};
    const double step{calculate_spline_learning_rate(candidate) * adjustment};
    // An effect that was made monotonic is also monotonic for shorter steps, but not necessarily for longer
    candidate.step = candidate.must_be_made_monotonic ? std::min(step, candidate.step) : step;
    const double linear{spline_boosting->weight_sum * (candidate.response.array() * fitted.array()).sum()};
    candidate.score = candidate.step * (2.0 * linear - candidate.step * spline_boosting->weight_sum * quadratic);
    candidate.max_score = 2.0 * candidate.step * linear; // Constraints cannot increase the linear part or the step
}

// Makes the effect in the model monotonic after the update
void APLRRegressor::make_spline_monotonic(SplineCandidate &candidate)
{
    const auto margins = get_tensor_margins(candidate);
    const MatrixXd current{candidate.model_values.size() > 0 ? MatrixXd(candidate.model_values / candidate.step) : MatrixXd::Zero(candidate.values.rows(), candidate.values.cols())};
    candidate.tensor_solver.make_monotonic(margins.first, margins.second, candidate.monotonic_constraint, candidate.other_monotonic_constraint, current, candidate.active_constraints, candidate.values);
    calculate_tensor_spline_step_and_score(candidate);
    candidate.must_be_made_monotonic = false;
}

// Fits interactions, and main effects with a monotonic constraint
void APLRRegressor::fit_tensor_spline(SplineCandidate &candidate)
{
    SplineBoostingState &state{*spline_boosting};
    const size_t rows{static_cast<size_t>(y_train.size())};
    const bool is_interaction{candidate.is_interaction};
    const auto margins = get_tensor_margins(candidate);
    const TensorMargin &first{margins.first};
    const TensorMargin &second{margins.second};
    const SplineRows &rows_of_first{state.rows[candidate.predictor]};
    const std::uint16_t *main_bin{rows_of_first.main_bin.data()};
    const std::uint8_t *bin{rows_of_first.margin_bin.data()};
    const std::uint8_t *other_bin{state.rows[candidate.other_predictor].margin_bin.data()};
    const Index size{first.bins.size()};
    auto find_cell = [&](size_t row)
    { return is_interaction ? static_cast<Index>(other_bin[row]) * size + bin[row] : static_cast<Index>(main_bin[row]); };
    const bool is_first_fit{candidate.tensor_solver.weights.size() == 0};
    const bool update_weights{is_first_fit || !state.weights_are_constant};
    MatrixXd &response{candidate.response};
    MatrixXd &bin_weights{candidate.bin_weights};
    response = MatrixXd::Zero(size, second.bins.size());
    double *response_data{response.data()};
    if (update_weights)
    {
        bin_weights = MatrixXd::Zero(size, second.bins.size());
        double *weight_data{bin_weights.data()};
        for (size_t row = 0; row < rows; ++row)
        {
            const Index cell{find_cell(row)};
            weight_data[cell] += state.weights[row];
            response_data[cell] += state.weighted_response[row];
        }
        bin_weights /= state.weight_sum;
        if (is_first_fit)
        {
            // Smoothing is enough for main effects when there are more than two knots
            const double weight_without_effect{is_interaction || first.knots.size() == 2 ? state.weight_without_effect : 0.0};
            candidate.tensor_solver = TensorSplineSolver(first, second, bin_weights, is_interaction ? interaction_degrees_of_freedom_used : spline_degrees_of_freedom_used, weight_without_effect);
        }
    }
    else
        for (size_t row = 0; row < rows; ++row)
            response_data[find_cell(row)] += state.weighted_response[row];
    candidate.score = candidate.max_score = 0.0;
    candidate.must_be_made_monotonic = false;
    if (!candidate.tensor_solver.is_valid)
        return;
    response /= state.weight_sum;
    candidate.values = candidate.tensor_solver.fit(first, second, response);
    calculate_tensor_spline_step_and_score(candidate);
    candidate.must_be_made_monotonic = candidate.monotonic_constraint != 0 || candidate.other_monotonic_constraint != 0;
}

// Fits the active candidates and sorts them by score. Monotonic fits are slow, so these are only done for candidates that could be among the best.
void APLRRegressor::fit_active_splines(size_t number_of_best_splines_needed)
{
    SplineBoostingState &state{*spline_boosting};
    const bool can_use_threads{y_train.size() > 2000};
    auto finish = [&](SplineCandidate &candidate)
    {
        if (!std::isfinite(candidate.score) || !candidate.values.allFinite())
            candidate.score = 0.0;
        // No more interactions can be added
        if (candidate.is_interaction && !candidate.is_in_model && state.interactions_in_model >= max_interactions)
            candidate.score = 0.0;
        if (!(candidate.score > 0.0))
            candidate.must_be_made_monotonic = false;
    };
    run_in_parallel(state.active.size(), can_use_threads, [&](size_t i)
                    {
        SplineCandidate &candidate{*state.candidates[state.active[i]]};
        if (candidate.is_linear)
            fit_linear_effect(candidate);
        else if (candidate.is_interaction || spline_predictors[candidate.predictor].monotonic_constraint != 0)
            fit_tensor_spline(candidate);
        else
            fit_spline_main_effect(candidate);
        finish(candidate); });

    std::vector<SplineCandidate *> to_make_monotonic;
    std::vector<double> best_scores; // Of finished candidates
    for (size_t index : state.active)
    {
        SplineCandidate *candidate{state.candidates[index].get()};
        if (candidate->must_be_made_monotonic)
            to_make_monotonic.push_back(candidate);
        else
            best_scores.push_back(candidate->score);
    }
    std::stable_sort(to_make_monotonic.begin(), to_make_monotonic.end(), [](const SplineCandidate *a, const SplineCandidate *b)
                     { return a->max_score > b->max_score; });
    const size_t batch_size{std::max<size_t>(can_use_threads ? cores_to_use : 1, 1)};
    for (size_t first = 0; first < to_make_monotonic.size(); first += batch_size)
    {
        std::sort(best_scores.begin(), best_scores.end(), std::greater<double>());
        if (best_scores.size() >= number_of_best_splines_needed && best_scores[number_of_best_splines_needed - 1] >= to_make_monotonic[first]->max_score)
        {
            for (size_t i = first; i < to_make_monotonic.size(); ++i)
                to_make_monotonic[i]->score = 0.0;
            break;
        }
        const size_t last{std::min(first + batch_size, to_make_monotonic.size())};
        run_in_parallel(last - first, can_use_threads, [&](size_t i)
                        {
            make_spline_monotonic(*to_make_monotonic[first + i]);
            finish(*to_make_monotonic[first + i]); });
        for (size_t i = first; i < last; ++i)
            best_scores.push_back(to_make_monotonic[i]->score);
    }
    std::stable_sort(state.active.begin(), state.active.end(), [&](size_t a, size_t b)
                     { return state.candidates[a]->score > state.candidates[b]->score; });
}

void APLRRegressor::add_spline_to_linear_predictor(const SplineCandidate &candidate, const MatrixXd &X, bool is_validation, VectorXd &linear_predictor)
{
    SplineBoostingState &state{*spline_boosting};
    std::vector<SplineRows> &rows{is_validation ? state.rows_validation : state.rows};
    const std::vector<size_t> &row_indexes{is_validation ? validation_indexes : train_indexes};
    const Index size{linear_predictor.size()};
    const double step{candidate.step};
    if (candidate.is_linear)
    {
        linear_predictor.array() += step * (candidate.values(0, 0) * (is_validation ? X_validation : X_train).col(candidate.predictor).array() + candidate.values(1, 0));
        return;
    }
    const bool store_positions{X.size() <= MAX_VALUES_WHEN_STORING_POSITIONS};
    // Returns a function that gives the position for a row
    auto get_positions = [&](size_t predictor, const auto &bins, const SplinePositionFinder &finder, std::vector<SplinePosition> &stored)
    {
        VectorXd &transformed{rows[predictor].transformed};
        const bool is_transformed{spline_predictors[predictor].scale.scale > 0.0};
        if (is_transformed && transformed.size() == 0)
            transformed = get_transformed_predictor(predictor, X, row_indexes);
        const double *x{is_transformed ? transformed.data() : X.col(predictor).data()};
        const size_t *indexes{is_transformed ? nullptr : row_indexes.data()};
        auto calculate = [x, indexes, bin = bins.data(), &finder](Index row)
        { return finder.find(bin[row], x[indexes ? indexes[row] : static_cast<size_t>(row)]); };
        if (store_positions && stored.empty())
        {
            stored.resize(size);
            for (Index row = 0; row < size; ++row)
                stored[row] = calculate(row);
        }
        return [calculate, position = store_positions ? stored.data() : nullptr](Index row)
        { return position ? position[row] : calculate(row); };
    };
    auto run_for_all_rows = [&](const auto &update_row)
    {
        const Index rows_per_task{ROWS_PER_TASK_WHEN_UPDATING_LINEAR_PREDICTOR};
        run_in_parallel(static_cast<size_t>((size + rows_per_task - 1) / rows_per_task), true, [&](size_t task)
                        {
            const Index first_row{static_cast<Index>(task) * rows_per_task};
            for (Index row = first_row; row < std::min(first_row + rows_per_task, size); ++row)
                update_row(row); });
    };
    if (!candidate.is_interaction)
    {
        const VectorXd &knots{spline_predictors[candidate.predictor].main_effect_knots()};
        SplineRows &predictor_rows{rows[candidate.predictor]};
        const auto get_position = get_positions(candidate.predictor, predictor_rows.main_bin, state.main_positions[candidate.predictor], predictor_rows.main_position);
        const double *f{candidate.values.data()};
        const MatrixXd second_derivatives{candidate.monotonic_constraint != 0 ? MatrixXd(spline_predictors[candidate.predictor].monotonic_margin.second_derivative_operator * candidate.values) : candidate.second_derivatives};
        const double *s{second_derivatives.data()};
        run_for_all_rows([&](Index row)
                         {
            const SplinePosition position{get_position(row)};
            const Index i{position.interval};
            const SplineWeights w(position.share, knots[i + 1] - knots[i]);
            linear_predictor[row] += step * (w.value_left * f[i] + w.value_right * f[i + 1] + w.curvature_left * s[i] + w.curvature_right * s[i + 1]); });
        return;
    }
    const TensorMargin &first{spline_predictors[candidate.predictor].margin};
    const TensorMargin &second{spline_predictors[candidate.other_predictor].margin};
    auto get_margin_positions = [&](size_t predictor)
    { return get_positions(predictor, rows[predictor].margin_bin, state.margin_positions[predictor], rows[predictor].margin_position); };
    const auto get_position = get_margin_positions(candidate.predictor);
    const auto get_other_position = get_margin_positions(candidate.other_predictor);
    // For each interval of the second predictor, only products with the values and second derivatives at its two knots are needed
    const MatrixXd &f{candidate.values};
    const MatrixXd f1{first.second_derivative_operator * f};
    const MatrixXd f2{f * second.second_derivative_operator.transpose()};
    const MatrixXd f12{first.second_derivative_operator * f2};
    run_for_all_rows([&](Index row)
                     {
        const SplinePosition position{get_position(row)}, other_position{get_other_position(row)};
        const Index i{position.interval}, j{other_position.interval};
        const SplineWeights a(position.share, first.knots[i + 1] - first.knots[i]);
        const SplineWeights b(other_position.share, second.knots[j + 1] - second.knots[j]);
        auto along_first = [&](const MatrixXd &value, const MatrixXd &curvature, Index column)
        {
            return a.value_left * value(i, column) + a.value_right * value(i + 1, column) + a.curvature_left * curvature(i, column) + a.curvature_right * curvature(i + 1, column);
        };
        linear_predictor[row] += step * (b.value_left * along_first(f, f1, j) + b.value_right * along_first(f, f1, j + 1) +
                                         b.curvature_left * along_first(f2, f12, j) + b.curvature_right * along_first(f2, f12, j + 1)); });
}

// Fits the eligible splines to the working residuals. Returns the best one, or null if none of them improves the model.
SplineCandidate *APLRRegressor::find_best_spline(size_t boosting_step)
{
    SplineBoostingState &state{*spline_boosting};
    const bool eligibility_is_used{ineligible_boosting_steps_added > 0 && max_eligible_terms > 0};
    const bool max_terms_was_just_reached{max_terms > 0 && state.terms_in_model >= max_terms && !state.only_terms_in_model_are_eligible};
    if (max_terms_was_just_reached)
        state.only_terms_in_model_are_eligible = true;
    const bool all_are_eligible{!eligibility_is_used || max_terms_was_just_reached || state.allowed_effects_have_changed || boosting_step % (ineligible_boosting_steps_added + 1) == 0};
    state.weights = sample_weight_train.array() * hessian_current.array();
    state.weighted_response = sample_weight_train.array() * neg_gradient_current.array();
    state.weight_sum = state.weights.sum();
    state.mean_response = state.weighted_response.sum() / state.weight_sum;
    state.weighted_response -= state.mean_response * state.weights;

    if (all_are_eligible)
    {
        state.active.clear();
        state.allowed_effects_have_changed = false;
        for (size_t i = 0; i < state.candidates.size(); ++i)
        {
            const SplineCandidate &candidate{*state.candidates[i]};
            const bool can_be_added{!state.only_terms_in_model_are_eligible && (!candidate.is_interaction || candidate.is_prespecified)};
            if ((candidate.is_in_model || can_be_added) && spline_is_allowed_in_this_boosting_step(candidate))
                state.active.push_back(i);
        }
        const bool can_add_interactions{!linear_effects_only_in_this_boosting_step && !non_linear_effects_allowed_in_this_boosting_step && !state.only_terms_in_model_are_eligible && state.interactions_in_model < max_interactions && !state.all_pairs.empty()};
        if (can_add_interactions)
        {
            // Screening all pairs is slow, so it is not done every time
            const size_t screenings_between{eligibility_is_used ? INTERACTION_SCREENINGS_BETWEEN_FULL_SCREENINGS : INTERACTION_SCREENINGS_BETWEEN_FULL_SCREENINGS * 10};
            const bool screen_all{state.screenings++ % screenings_between == 0 || state.all_pairs.size() <= INTERACTION_SCREENING_MAX_PAIRS_BETWEEN_FULL_SCREENINGS};
            const std::vector<std::pair<size_t, size_t>> &pairs{screen_all ? state.all_pairs : state.promising_pairs};
            const std::vector<double> scores{screen_interactions(pairs, state.screening_bins)};
            std::vector<size_t> order(pairs.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b)
                             { return scores[a] > scores[b]; });
            std::vector<std::pair<size_t, size_t>> best_pairs;
            size_t new_pairs{0};
            const size_t max_new_pairs{std::max<size_t>(max_eligible_terms, 1)};
            for (auto &index : order)
            {
                if (!(scores[index] > 0.0) || best_pairs.size() >= INTERACTION_SCREENING_MAX_PAIRS_BETWEEN_FULL_SCREENINGS)
                    break;
                if (!spline_interaction_is_usable(pairs[index]))
                    continue;
                best_pairs.push_back(pairs[index]);
                if (new_pairs >= max_new_pairs)
                    continue;
                const auto existing = state.interaction_candidates.find(pairs[index]);
                if (existing != state.interaction_candidates.end())
                {
                    if (!state.candidates[existing->second]->is_in_model)
                    {
                        state.active.push_back(existing->second);
                        ++new_pairs;
                    }
                    continue;
                }
                state.active.push_back(state.candidates.size());
                SplineCandidate candidate;
                candidate.predictor = pairs[index].first;
                candidate.other_predictor = pairs[index].second;
                candidate.is_interaction = true;
                add_spline_candidate(std::move(candidate));
                ++new_pairs;
            }
            if (screen_all)
                state.promising_pairs = best_pairs;
        }
    }

    fit_active_splines(eligibility_is_used && all_are_eligible ? max_eligible_terms : 1);
    SplineCandidate *best{state.active.empty() ? nullptr : state.candidates[state.active.front()].get()};
    if (eligibility_is_used && state.active.size() > max_eligible_terms)
        state.active.resize(max_eligible_terms);
    return best && best->score > 0.0 ? best : nullptr;
}

// The linear predictor must be updated before calling this
void APLRRegressor::add_spline_to_model(SplineCandidate &selected)
{
    SplineBoostingState &state{*spline_boosting};
    if (selected.model_values.size() == 0)
        selected.model_values = MatrixXd::Zero(selected.values.rows(), selected.values.cols());
    selected.model_values += selected.step * selected.values;
    if (selected.is_interaction && !selected.is_in_model)
        ++state.interactions_in_model;
    if (!selected.is_in_model)
        ++state.terms_in_model;
    selected.is_in_model = true;
    if (!selected.has_changed_since_best)
    {
        selected.has_changed_since_best = true;
        state.changed_since_best.push_back(&selected);
    }
}

void APLRRegressor::save_splines_if_validation_error_is_lowest(double validation_error)
{
    SplineBoostingState &state{*spline_boosting};
    if (!(validation_error < state.best_error))
        return;
    state.best_error = validation_error;
    if (state.save_best_linear_predictor)
    {
        state.best_intercept = intercept;
        state.best_linear_predictor = linear_predictor_current;
        state.best_linear_predictor_validation = linear_predictor_current_validation;
    }
    for (SplineCandidate *candidate : state.changed_since_best)
    {
        candidate->best_model_values = candidate->model_values;
        candidate->has_changed_since_best = false;
    }
    state.changed_since_best.clear();
}

// Used before more kinds of effects are allowed, which prevents overfitting
void APLRRegressor::return_to_the_best_boosting_step_for_splines()
{
    SplineBoostingState &state{*spline_boosting};
    state.allowed_effects_have_changed = true;
    state.only_terms_in_model_are_eligible = false; // Is determined again
    if (state.best_linear_predictor.size() == 0)
        return;
    for (SplineCandidate *candidate : state.changed_since_best)
    {
        candidate->model_values = candidate->best_model_values;
        candidate->has_changed_since_best = false;
        if (candidate->model_values.size() == 0)
        {
            candidate->is_in_model = false;
            --state.terms_in_model;
            if (candidate->is_interaction)
                --state.interactions_in_model;
        }
    }
    state.changed_since_best.clear();
    intercept = state.best_intercept;
    linear_predictor_current = state.best_linear_predictor;
    linear_predictor_current_validation = state.best_linear_predictor_validation;
    update_predictions();
    update_gradient_and_hessian_for_splines();
}

// Creates terms with the splines from the boosting step with the lowest validation error
void APLRRegressor::create_spline_terms(const MatrixXd &X)
{
    SplineBoostingState &state{*spline_boosting};
    const double training_weight_sum{sample_weight_train.sum()};
    std::vector<CoefficientChange> changes;
    double intercept_update{0.0};
    for (auto &candidate : state.candidates)
    {
        if (candidate->best_model_values.size() == 0)
            continue;
        const SplinePredictor &predictor{spline_predictors[candidate->predictor]};
        const SplinePredictor &other_predictor{spline_predictors[candidate->other_predictor]};
        Term term(candidate->predictor);
        term.coefficient = 1.0;
        const MatrixXd &values{candidate->best_model_values};
        const bool has_two_values{!candidate->is_interaction && predictor.knots.size() == 2};
        if (candidate->is_linear)
        {
            term.coefficient = values(0, 0);
            intercept_update += values(1, 0);
        }
        else if (has_two_values)
        {
            term.coefficient = (values(1, 0) - values(0, 0)) / (predictor.knots[1] - predictor.knots[0]);
            intercept_update += values(0, 0) - term.coefficient * predictor.knots[0];
        }
        else
        {
            std::shared_ptr<Spline> spline{std::make_shared<Spline>()};
            spline->scale = predictor.scale;
            spline->min_value = predictor.min_value;
            spline->max_value = predictor.max_value;
            spline->values = values;
            if (candidate->is_interaction)
            {
                term.given_terms.push_back(Term(candidate->other_predictor));
                spline->knots = predictor.margin.knots;
                spline->other_knots = other_predictor.margin.knots;
                spline->other_scale = other_predictor.scale;
                spline->other_min_value = other_predictor.min_value;
                spline->other_max_value = other_predictor.max_value;
                spline->d2 = predictor.margin.second_derivative_operator * values;
                spline->other_d2 = values * other_predictor.margin.second_derivative_operator.transpose();
                spline->d2_other_d2 = predictor.margin.second_derivative_operator * spline->other_d2;
            }
            else
            {
                spline->knots = predictor.main_effect_knots();
                spline->d2 = calculate_second_derivatives(spline->knots, values.col(0));
            }
            term.spline = spline;
            const VectorXd contributions{term.calculate(X, true)};
            const VectorXd contributions_in_training{VectorXd::NullaryExpr(y_train.size(), [&](Index row)
                                                                           { return contributions[train_indexes[row]]; })};
            const double mean{contributions_in_training.dot(sample_weight_train) / training_weight_sum};
            spline->add_constant(-mean);
            intercept_update += mean;
        }
        terms.push_back(std::move(term));
        changes.push_back({0, terms.size() - 1, terms.back().coefficient});
    }
    // Changes must be sorted by boosting step
    coefficient_changes.insert(coefficient_changes.begin(), changes.begin(), changes.end());
    intercept_steps.array() += intercept_update;
    spline_boosting.reset();
}

void APLRRegressor::execute_spline_boosting_steps(Eigen::Index fold_index, const MatrixXd &X)
{
    stopped_early = false;
    abort_boosting = false;
    update_gradient_and_hessian_for_splines();
    begin_spline_boosting(X);
    spline_boosting->save_best_linear_predictor = num_first_steps_with_linear_effects_only > 0 || boosting_steps_before_interactions_are_allowed > 0;
    size_t steps_used{0};
    for (size_t boosting_step = 0; boosting_step < m; ++boosting_step)
    {
        linear_effects_only_in_this_boosting_step = num_first_steps_with_linear_effects_only > boosting_step;
        non_linear_effects_allowed_in_this_boosting_step = boosting_steps_before_interactions_are_allowed > boosting_step && !linear_effects_only_in_this_boosting_step;
        const bool some_effects_are_not_allowed{linear_effects_only_in_this_boosting_step || non_linear_effects_allowed_in_this_boosting_step};
        const size_t last_step_before_more_effects_are_allowed{std::min(linear_effects_only_in_this_boosting_step ? num_first_steps_with_linear_effects_only : std::max<size_t>(boosting_steps_before_interactions_are_allowed, 1), m) - 1};
        SplineCandidate *selected{find_best_spline(boosting_step)};
        const double intercept_update{v * spline_boosting->mean_response};
        linear_predictor_current.array() += intercept_update;
        linear_predictor_current_validation.array() += intercept_update;
        intercept += intercept_update;
        intercept_steps[boosting_step] = intercept;
        if (selected)
        {
            add_spline_to_linear_predictor(*selected, X, false, linear_predictor_current);
            add_spline_to_linear_predictor(*selected, X, true, linear_predictor_current_validation);
            add_spline_to_model(*selected);
        }
        update_predictions();
        if (loss_function == "group_mse_cycle")
            group_cycle_predictor_index = (group_cycle_predictor_index + 1) % group_cycle_train.size();
        update_gradient_and_hessian_for_splines();
        calculate_and_validate_validation_error(boosting_step);
        steps_used = boosting_step + 1;
        save_splines_if_validation_error_is_lowest(validation_error_steps(boosting_step, 0));
        if (verbosity >= 2)
            emit_progress_message("Fold: " + std::to_string(fold_index) + ". Boosting step: " + std::to_string(boosting_step + 1) + ". Interactions: " + std::to_string(spline_boosting->interactions_in_model) + ". Validation error: " + std::to_string(validation_error_steps(boosting_step, 0)) + ".");
        const bool no_improvement_was_found{!selected && is_approximately_zero(intercept_update) && loss_function != "group_mse_cycle"};
        if (no_improvement_was_found)
            (some_effects_are_not_allowed ? stopped_early : abort_boosting) = true;
        if (!abort_boosting && !stopped_early)
            abort_boosting_when_no_validation_error_improvement_in_the_last_early_stopping_rounds(boosting_step);
        abort_boosting_when_time_limit_is_reached(boosting_step);
        if (abort_boosting)
            break;
        if (some_effects_are_not_allowed && (stopped_early || boosting_step == last_step_before_more_effects_are_allowed))
        {
            stopped_early = false;
            boosting_step = last_step_before_more_effects_are_allowed;
            best_m_so_far = boosting_step; // Otherwise, early stopping could end training shortly after more effects are allowed
            return_to_the_best_boosting_step_for_splines();
        }
    }
    linear_effects_only_in_this_boosting_step = false;
    non_linear_effects_allowed_in_this_boosting_step = false;
    validation_error_steps.conservativeResize(steps_used, 1);
    intercept_steps.conservativeResize(steps_used);
    create_spline_terms(X);
}

void APLRRegressor::throw_error_if_parameters_are_not_supported_for_term_type(const std::vector<size_t> &prioritized_predictors_indexes)
{
    if (term_type == "aplr")
        return;
    if (term_type != "spline")
        throw std::runtime_error("term_type must be \"aplr\" or \"spline\".");
    if (!prioritized_predictors_indexes.empty())
        throw std::runtime_error("prioritized_predictors_indexes is not supported when term_type is \"spline\". Use term_type \"aplr\" instead.");
    if (interaction_knots < 2)
        throw std::runtime_error("interaction_knots must be at least 2.");
    for (double degrees_of_freedom : {spline_degrees_of_freedom, interaction_degrees_of_freedom})
    {
        const bool is_automatic{degrees_of_freedom == 0.0};
        if (!is_automatic && !(degrees_of_freedom >= 1.0))
            throw std::runtime_error("spline_degrees_of_freedom and interaction_degrees_of_freedom must be at least 1, or 0 to choose them automatically.");
    }
    if (!std::isfinite(interaction_degrees_of_freedom_multiplier) || interaction_degrees_of_freedom_multiplier <= 0.0)
        throw std::runtime_error("interaction_degrees_of_freedom_multiplier must be finite and greater than 0.");
}

// More degrees of freedom are only useful when there is enough information in the response. The thresholds were chosen with benchmarks.
double calculate_automatic_spline_degrees_of_freedom(double effective_observations)
{
    effective_observations += 0.000001; // So that rounding errors from weights do not matter
    if (effective_observations < 300.0)
        return 3.0;
    if (effective_observations < 1500.0)
        return 4.0;
    return 6.0;
}

void APLRRegressor::determine_degrees_of_freedom(const VectorXd &y, const VectorXd &sample_weight, const MatrixXi &cv_observations)
{
    spline_degrees_of_freedom_used = NAN_DOUBLE;
    interaction_degrees_of_freedom_used = NAN_DOUBLE;
    if (term_type != "spline")
        return;
    spline_degrees_of_freedom_used = spline_degrees_of_freedom == 0.0 ? calculate_automatic_spline_degrees_of_freedom(calculate_effective_observations(y, sample_weight, cv_observations)) : spline_degrees_of_freedom;
    interaction_degrees_of_freedom_used = interaction_degrees_of_freedom == 0.0 ? std::max(spline_degrees_of_freedom_used * interaction_degrees_of_freedom_multiplier, 1.0) : interaction_degrees_of_freedom;
}

// Splines for the same predictors have the same knots in all cross-validation folds. Their weighted average is therefore also such a spline,
// so that the final model only needs one term for each predictor or pair of predictors.
void APLRRegressor::merge_splines()
{
    std::map<std::vector<size_t>, size_t> first_terms;
    for (size_t i = 0; i < terms.size(); ++i)
    {
        Term &term{terms[i]};
        if (!term.spline)
            continue;
        std::shared_ptr<Spline> spline{std::make_shared<Spline>(*term.spline)};
        spline->multiply_by(term.coefficient);
        std::vector<size_t> predictors{term.base_term};
        if (spline->is_interaction())
            predictors.push_back(term.given_terms[0].base_term);
        const auto existing = first_terms.find(predictors);
        if (existing == first_terms.end())
        {
            first_terms[predictors] = i;
            term.spline = spline;
            term.coefficient = 1.0;
        }
        else
        {
            terms[existing->second].spline->add(*spline);
            term.coefficient = 0.0;
        }
    }
}

// A linear effect is also a spline, so a predictor that has both only needs one term. This is not possible if the predictor was transformed,
// because a spline of the transformed predictor cannot be exactly linear. Call merge_splines first.
void APLRRegressor::merge_linear_effects_into_splines(const MatrixXd &X)
{
    std::map<size_t, Spline *> splines;
    for (auto &term : terms)
        if (term.spline && !term.spline->is_interaction() && !is_approximately_zero(term.coefficient) && !(term.spline->scale.scale > 0.0))
            splines[term.base_term] = term.spline.get();
    for (auto &term : terms)
    {
        const auto existing = splines.find(term.base_term);
        if (term.spline || !term.given_terms.empty() || existing == splines.end())
            continue;
        Spline &spline{*existing->second};
        const double mean{X.col(term.base_term).mean()}; // So that the average contribution of the spline does not change
        spline.values.col(0) += term.coefficient * (spline.knots.array() - mean).matrix();
        intercept += term.coefficient * mean;
        term.coefficient = 0.0;
    }
}

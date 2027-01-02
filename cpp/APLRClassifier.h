#pragma once
#include <string>
#include <vector>
#include <map>
#include <chrono>
#include <cmath>
#include <algorithm>
#include "../dependencies/eigen-3.4.0/Eigen/Dense"
#include "APLRRegressor.h"
#include "CppDataFrame.h"
#include "functions.h"
#include "Preprocessor.h"
#include "constants.h"

using namespace Eigen;

class APLRClassifier
{
private:
    void initialize();
    void find_categories(const std::vector<std::string> &y);
    VectorXd create_response(const std::vector<std::string> &y, const std::string &category);
    double determine_spline_degrees_of_freedom(const std::vector<std::string> &y, const VectorXd &sample_weight, const MatrixXi &cv_observations);
    void train_logit_models(const MatrixXd &X, const std::vector<std::string> &y, const VectorXd &sample_weight, const std::vector<std::string> &X_names,
                            const MatrixXi &cv_observations, const std::vector<size_t> &prioritized_predictors_indexes,
                            const std::vector<int> &monotonic_constraints, const std::vector<std::vector<size_t>> &interaction_constraints,
                            const std::vector<double> &predictor_learning_rates, const std::vector<double> &predictor_penalties_for_non_linearity,
                            const std::vector<double> &predictor_penalties_for_interactions,
                            const std::vector<double> &predictor_min_observations_in_split, const std::vector<std::vector<size_t>> &interactions_without_main_effects);
    template <typename Function>
    auto use_preprocessed_data(const MatrixXd &X, const Function &function);
    template <typename Function>
    auto use_preprocessed_data(const CppDataFrame &X_df, const Function &function);
    void define_cv_observations(const std::vector<std::string> &y, const MatrixXi &cv_observations_);
    void invert_second_model_in_two_class_case(APLRRegressor &second_model);
    void calculate_validation_metrics();
    void calculate_unique_term_affiliations();
    void throw_error_if_not_fitted();
    void cleanup_after_fit();
    void start_fit_timer();
    void start_fit_timer_if_not_started();
    void throw_error_if_time_limit_is_invalid();
    double compute_time_limit_for_logit_model(size_t logit_models_left);
    std::chrono::steady_clock::time_point fit_start_time;
    bool fit_timer_started;

public:
    size_t m;
    double v;
    size_t cv_folds;
    size_t n_jobs;
    uint_fast32_t random_state;
    size_t bins;
    size_t verbosity;
    size_t max_interaction_level;
    size_t max_interactions;
    double min_observations_in_split;
    size_t ineligible_boosting_steps_added;
    size_t max_eligible_terms;
    CvObservations cv_observations;
    MatrixXd validation_error_steps;
    double cv_error;
    VectorXd feature_importance;
    std::vector<std::string> categories;
    std::map<std::string, APLRRegressor> logit_models; // Key is category and value is logit model
    size_t boosting_steps_before_interactions_are_allowed;
    bool monotonic_constraints_ignore_interactions;
    size_t early_stopping_rounds;
    size_t num_first_steps_with_linear_effects_only;
    double penalty_for_non_linearity;
    double penalty_for_interactions;
    size_t max_terms;
    std::vector<std::string> unique_term_affiliations;
    std::map<std::string, size_t> unique_term_affiliation_map;
    std::vector<std::vector<size_t>> base_predictors_in_each_unique_term_affiliation;
    double ridge_penalty;
    std::function<void(const std::string &)> progress_callback;
    Preprocessor preprocessor;
    bool preprocess;
    double validation_ratio;
    double time_limit;
    std::string term_type{"aplr"};
    size_t interaction_knots{10};
    double spline_degrees_of_freedom{0.0};      // 0 means automatic
    double interaction_degrees_of_freedom{0.0}; // 0 means that the multiplier is used
    double interaction_degrees_of_freedom_multiplier{2.0};

    APLRClassifier(size_t m = 10000, double v = 0.5, uint_fast32_t random_state = std::numeric_limits<uint_fast32_t>::lowest(), size_t n_jobs = 0,
                   size_t cv_folds = 5, size_t bins = 300, size_t verbosity = 0, size_t max_interaction_level = 1,
                   size_t max_interactions = 100000, double min_observations_in_split = 0.3, size_t ineligible_boosting_steps_added = 15, size_t max_eligible_terms = 7,
                   size_t boosting_steps_before_interactions_are_allowed = 0, bool monotonic_constraints_ignore_interactions = false,
                   size_t early_stopping_rounds = 200, size_t num_first_steps_with_linear_effects_only = 0, double penalty_for_non_linearity = 0.0,
                   double penalty_for_interactions = 0.5, size_t max_terms = 0, double ridge_penalty = 0.0001, bool preprocess = true, double validation_ratio = std::numeric_limits<double>::quiet_NaN(),
                   double time_limit = std::numeric_limits<double>::quiet_NaN());
    APLRClassifier(const APLRClassifier &other);
    ~APLRClassifier();
    void adjust_arguments_and_fit(const MatrixXd &X, const std::vector<std::string> &y, const VectorXd &sample_weight, const std::vector<std::string> &X_names, const MatrixXi &cv_observations, const std::vector<size_t> &prioritized_predictors_indexes, const std::vector<int> &monotonic_constraints, const std::vector<std::vector<size_t>> &interaction_constraints, const std::vector<double> &predictor_learning_rates, const std::vector<double> &predictor_penalties_for_non_linearity, const std::vector<double> &predictor_penalties_for_interactions, const std::vector<double> &predictor_min_observations_in_split, const std::vector<std::vector<size_t>> &interactions_without_main_effects);
    void fit_internal(const MatrixXd &X, const std::vector<std::string> &y, const VectorXd &sample_weight = VectorXd(0),
                      const std::vector<std::string> &X_names = {}, const MatrixXi &cv_observations = MatrixXi(0, 0),
                      const std::vector<size_t> &prioritized_predictors_indexes = {}, const std::vector<int> &monotonic_constraints = {},
                      const std::vector<std::vector<size_t>> &interaction_constraints = {}, const std::vector<double> &predictor_learning_rates = {},
                      const std::vector<double> &predictor_penalties_for_non_linearity = {},
                      const std::vector<double> &predictor_penalties_for_interactions = {},
                      const std::vector<double> &predictor_min_observations_in_split = {}, const std::vector<std::vector<size_t>> &interactions_without_main_effects = {});
    void fit(const MatrixXd &X, const std::vector<std::string> &y, const VectorXd &sample_weight = VectorXd(0),
             const std::vector<std::string> &X_names = {}, const MatrixXi &cv_observations = MatrixXi(0, 0),
             const std::vector<size_t> &prioritized_predictors_indexes = {}, const std::vector<int> &monotonic_constraints = {},
             const std::vector<std::vector<size_t>> &interaction_constraints = {}, const std::vector<double> &predictor_learning_rates = {},
             const std::vector<double> &predictor_penalties_for_non_linearity = {},
             const std::vector<double> &predictor_penalties_for_interactions = {},
             const std::vector<double> &predictor_min_observations_in_split = {}, const std::vector<std::vector<size_t>> &interactions_without_main_effects = {});
    void fit(const CppDataFrame &X_df, const std::vector<std::string> &y, const VectorXd &sample_weight = VectorXd(0), const std::vector<std::string> &X_names = {},
             const MatrixXi &cv_observations = MatrixXi(0, 0), const std::vector<size_t> &prioritized_predictors_indexes = {},
             const std::vector<int> &monotonic_constraints = {}, const std::vector<std::vector<size_t>> &interaction_constraints = {},
             const std::vector<double> &predictor_learning_rates = {}, const std::vector<double> &predictor_penalties_for_non_linearity = {},
             const std::vector<double> &predictor_penalties_for_interactions = {}, const std::vector<double> &predictor_min_observations_in_split = {}, const std::vector<std::vector<size_t>> &interactions_without_main_effects = {});
    MatrixXd predict_class_probabilities(const MatrixXd &X, bool cap_predictions_to_minmax_in_training = true);
    MatrixXd predict_class_probabilities_internal(const MatrixXd &X, bool cap_predictions_to_minmax_in_training = true);
    std::vector<std::string> predict(const MatrixXd &X, bool cap_predictions_to_minmax_in_training = true);
    std::vector<std::string> predict_internal(const MatrixXd &X, bool cap_predictions_to_minmax_in_training = true);
    MatrixXd calculate_local_feature_contribution(const MatrixXd &X, bool cap_predictions_to_minmax_in_training = true);
    MatrixXd calculate_local_feature_contribution_internal(const MatrixXd &X, bool cap_predictions_to_minmax_in_training = true);
    std::vector<std::string> get_categories();
    APLRRegressor get_logit_model(const std::string &category);
    MatrixXd get_validation_error_steps();
    double get_cv_error();
    VectorXd get_feature_importance();
    std::vector<std::string> get_unique_term_affiliations();
    std::vector<std::vector<size_t>> get_base_predictors_in_each_unique_term_affiliation();
    MatrixXd predict_class_probabilities(const CppDataFrame &X_df, bool cap_predictions_to_minmax_in_training = true);
    std::vector<std::string> predict(const CppDataFrame &X_df, bool cap_predictions_to_minmax_in_training = true);
    MatrixXd calculate_local_feature_contribution(const CppDataFrame &X_df, bool cap_predictions_to_minmax_in_training = true);
    void clear_cv_results();
    void set_progress_callback(const std::function<void(const std::string &)> &callback);
    void clear_progress_callback();
};

APLRClassifier::APLRClassifier(size_t m, double v, uint_fast32_t random_state, size_t n_jobs, size_t cv_folds,
                               size_t bins, size_t verbosity, size_t max_interaction_level, size_t max_interactions,
                               double min_observations_in_split, size_t ineligible_boosting_steps_added, size_t max_eligible_terms,
                               size_t boosting_steps_before_interactions_are_allowed, bool monotonic_constraints_ignore_interactions,
                               size_t early_stopping_rounds, size_t num_first_steps_with_linear_effects_only, double penalty_for_non_linearity,
                               double penalty_for_interactions, size_t max_terms, double ridge_penalty, bool preprocess, double validation_ratio,
                               double time_limit)
    : m{m}, v{v}, random_state{random_state}, n_jobs{n_jobs}, cv_folds{cv_folds},
      bins{bins}, verbosity{verbosity}, max_interaction_level{max_interaction_level},
      max_interactions{max_interactions}, min_observations_in_split{min_observations_in_split},
      ineligible_boosting_steps_added{ineligible_boosting_steps_added}, max_eligible_terms{max_eligible_terms},
      boosting_steps_before_interactions_are_allowed{boosting_steps_before_interactions_are_allowed},
      monotonic_constraints_ignore_interactions{monotonic_constraints_ignore_interactions}, early_stopping_rounds{early_stopping_rounds},
      num_first_steps_with_linear_effects_only{num_first_steps_with_linear_effects_only}, penalty_for_non_linearity{penalty_for_non_linearity},
      penalty_for_interactions{penalty_for_interactions}, max_terms{max_terms}, ridge_penalty{ridge_penalty},
      preprocess{preprocess}, validation_ratio{validation_ratio}, time_limit{time_limit}, fit_timer_started{false}
{
}

APLRClassifier::APLRClassifier(const APLRClassifier &other)
    : m{other.m}, v{other.v}, random_state{other.random_state}, n_jobs{other.n_jobs}, cv_folds{other.cv_folds},
      bins{other.bins}, verbosity{other.verbosity},
      max_interaction_level{other.max_interaction_level}, max_interactions{other.max_interactions},
      min_observations_in_split{other.min_observations_in_split}, ineligible_boosting_steps_added{other.ineligible_boosting_steps_added},
      max_eligible_terms{other.max_eligible_terms}, logit_models{other.logit_models}, categories{other.categories},
      cv_observations{other.cv_observations}, validation_error_steps{other.validation_error_steps}, cv_error{other.cv_error},
      feature_importance{other.feature_importance},
      boosting_steps_before_interactions_are_allowed{other.boosting_steps_before_interactions_are_allowed},
      monotonic_constraints_ignore_interactions{other.monotonic_constraints_ignore_interactions},
      early_stopping_rounds{other.early_stopping_rounds},
      num_first_steps_with_linear_effects_only{other.num_first_steps_with_linear_effects_only},
      penalty_for_non_linearity{other.penalty_for_non_linearity}, penalty_for_interactions{other.penalty_for_interactions},
      max_terms{other.max_terms}, unique_term_affiliations{other.unique_term_affiliations},
      unique_term_affiliation_map{other.unique_term_affiliation_map},
      base_predictors_in_each_unique_term_affiliation{other.base_predictors_in_each_unique_term_affiliation},
      ridge_penalty{other.ridge_penalty}, preprocessor{other.preprocessor}, preprocess{other.preprocess},
      validation_ratio{other.validation_ratio}, progress_callback{other.progress_callback}, time_limit{other.time_limit}, term_type{other.term_type}, interaction_knots{other.interaction_knots}, spline_degrees_of_freedom{other.spline_degrees_of_freedom}, interaction_degrees_of_freedom{other.interaction_degrees_of_freedom}, interaction_degrees_of_freedom_multiplier{other.interaction_degrees_of_freedom_multiplier}, fit_timer_started{false}
{
}

APLRClassifier::~APLRClassifier()
{
}

void APLRClassifier::start_fit_timer()
{
    fit_start_time = std::chrono::steady_clock::now();
    fit_timer_started = true;
}

void APLRClassifier::start_fit_timer_if_not_started()
{
    if (!fit_timer_started)
        start_fit_timer();
}

void APLRClassifier::throw_error_if_time_limit_is_invalid()
{
    bool time_limit_is_negative{!std::isnan(time_limit) && std::isless(time_limit, 0.0)};
    if (time_limit_is_negative)
        throw std::runtime_error("time_limit must be a non-negative number of seconds, or NaN to disable the time limit.");
}

double APLRClassifier::compute_time_limit_for_logit_model(size_t logit_models_left)
{
    if (std::isnan(time_limit))
        return time_limit;
    double seconds_elapsed{std::chrono::duration<double>(std::chrono::steady_clock::now() - fit_start_time).count()};
    double seconds_remaining{std::max(time_limit - seconds_elapsed, 0.0)};
    return seconds_remaining / static_cast<double>(logit_models_left);
}

void APLRClassifier::fit(const MatrixXd &X, const std::vector<std::string> &y, const VectorXd &sample_weight, const std::vector<std::string> &X_names,
                         const MatrixXi &cv_observations, const std::vector<size_t> &prioritized_predictors_indexes,
                         const std::vector<int> &monotonic_constraints, const std::vector<std::vector<size_t>> &interaction_constraints,
                         const std::vector<double> &predictor_learning_rates, const std::vector<double> &predictor_penalties_for_non_linearity,
                         const std::vector<double> &predictor_penalties_for_interactions,
                         const std::vector<double> &predictor_min_observations_in_split, const std::vector<std::vector<size_t>> &interactions_without_main_effects)
{
    start_fit_timer();
    if (preprocess)
    {
        preprocessor.fit(X, sample_weight, X_names);
        const std::vector<std::string> transformed_names{preprocessor.is_fitted() ? preprocessor.get_transformed_column_names() : X_names};
        MatrixXd X_transformed;
        const bool X_must_be_transformed{!preprocessor.transform_would_return_an_equal_matrix(X, X_names)};
        if (X_must_be_transformed)
            X_transformed = preprocessor.transform(X, X_names).first;
        adjust_arguments_and_fit(X_must_be_transformed ? X_transformed : X, y, sample_weight, transformed_names, cv_observations,
                                 prioritized_predictors_indexes, monotonic_constraints, interaction_constraints, predictor_learning_rates,
                                 predictor_penalties_for_non_linearity, predictor_penalties_for_interactions,
                                 predictor_min_observations_in_split, interactions_without_main_effects);
    }
    else
    {
        APLRRegressor::throw_error_if_interactions_without_main_effects_are_invalid(static_cast<size_t>(X.cols()), interactions_without_main_effects);
        fit_internal(X, y, sample_weight, X_names, cv_observations, prioritized_predictors_indexes, monotonic_constraints, interaction_constraints, predictor_learning_rates, predictor_penalties_for_non_linearity, predictor_penalties_for_interactions, predictor_min_observations_in_split, interactions_without_main_effects);
    }
}

// Arguments that refer to predictors in the original data are changed so that they refer to the preprocessed data
void APLRClassifier::adjust_arguments_and_fit(const MatrixXd &X, const std::vector<std::string> &y, const VectorXd &sample_weight, const std::vector<std::string> &X_names, const MatrixXi &cv_observations, const std::vector<size_t> &prioritized_predictors_indexes, const std::vector<int> &monotonic_constraints, const std::vector<std::vector<size_t>> &interaction_constraints, const std::vector<double> &predictor_learning_rates, const std::vector<double> &predictor_penalties_for_non_linearity, const std::vector<double> &predictor_penalties_for_interactions, const std::vector<double> &predictor_min_observations_in_split, const std::vector<std::vector<size_t>> &interactions_without_main_effects)
{
    std::vector<size_t> adjusted_prioritized_predictors_indexes;
    std::vector<int> adjusted_monotonic_constraints;
    std::vector<std::vector<size_t>> adjusted_interaction_constraints;
    std::vector<double> adjusted_predictor_learning_rates;
    std::vector<double> adjusted_predictor_penalties_for_non_linearity;
    std::vector<double> adjusted_predictor_penalties_for_interactions;
    std::vector<double> adjusted_predictor_min_observations_in_split;
    APLRRegressor::adjust_fit_arguments(preprocessor, X.cols(),
                                        prioritized_predictors_indexes, monotonic_constraints, interaction_constraints,
                                        predictor_learning_rates, predictor_penalties_for_non_linearity,
                                        predictor_penalties_for_interactions, predictor_min_observations_in_split,
                                        adjusted_prioritized_predictors_indexes,
                                        adjusted_monotonic_constraints,
                                        adjusted_interaction_constraints,
                                        adjusted_predictor_learning_rates,
                                        adjusted_predictor_penalties_for_non_linearity,
                                        adjusted_predictor_penalties_for_interactions,
                                        adjusted_predictor_min_observations_in_split);
    fit_internal(X, y, sample_weight, X_names, cv_observations,
                 adjusted_prioritized_predictors_indexes,
                 adjusted_monotonic_constraints,
                 adjusted_interaction_constraints,
                 adjusted_predictor_learning_rates,
                 adjusted_predictor_penalties_for_non_linearity,
                 adjusted_predictor_penalties_for_interactions,
                 adjusted_predictor_min_observations_in_split,
                 APLRRegressor::adjust_interactions_without_main_effects(preprocessor, interactions_without_main_effects));
}

void APLRClassifier::fit_internal(const MatrixXd &X, const std::vector<std::string> &y, const VectorXd &sample_weight, const std::vector<std::string> &X_names,
                                  const MatrixXi &cv_observations, const std::vector<size_t> &prioritized_predictors_indexes, const std::vector<int> &monotonic_constraints, const std::vector<std::vector<size_t>> &interaction_constraints, const std::vector<double> &predictor_learning_rates, const std::vector<double> &predictor_penalties_for_non_linearity, const std::vector<double> &predictor_penalties_for_interactions, const std::vector<double> &predictor_min_observations_in_split, const std::vector<std::vector<size_t>> &interactions_without_main_effects)
{
    start_fit_timer_if_not_started();
    throw_error_if_time_limit_is_invalid();
    initialize();
    find_categories(y);
    define_cv_observations(y, cv_observations);

    try
    {
        train_logit_models(X, y, sample_weight, X_names, cv_observations, prioritized_predictors_indexes, monotonic_constraints,
                           interaction_constraints, predictor_learning_rates, predictor_penalties_for_non_linearity,
                           predictor_penalties_for_interactions, predictor_min_observations_in_split, interactions_without_main_effects);
    }
    catch (...)
    {
        initialize(); // The model is not usable
        throw;
    }
    calculate_unique_term_affiliations();
    calculate_validation_metrics();
    cleanup_after_fit();
    fit_timer_started = false;
}

void APLRClassifier::train_logit_models(const MatrixXd &X, const std::vector<std::string> &y, const VectorXd &sample_weight, const std::vector<std::string> &X_names,
                                        const MatrixXi &cv_observations, const std::vector<size_t> &prioritized_predictors_indexes,
                                        const std::vector<int> &monotonic_constraints, const std::vector<std::vector<size_t>> &interaction_constraints,
                                        const std::vector<double> &predictor_learning_rates, const std::vector<double> &predictor_penalties_for_non_linearity,
                                        const std::vector<double> &predictor_penalties_for_interactions,
                                        const std::vector<double> &predictor_min_observations_in_split, const std::vector<std::vector<size_t>> &interactions_without_main_effects)
{
    const double spline_degrees_of_freedom_used{determine_spline_degrees_of_freedom(y, sample_weight, cv_observations)};
    bool two_class_case{categories.size() == 2};
    if (two_class_case)
    {
        logit_models[categories[0]] = APLRRegressor(m, v, random_state, "binomial", "logit", n_jobs, cv_folds,
                                                    bins, verbosity, max_interaction_level, max_interactions, min_observations_in_split, ineligible_boosting_steps_added,
                                                    max_eligible_terms, 1.5, "default", 0.5);
        logit_models[categories[0]].boosting_steps_before_interactions_are_allowed = boosting_steps_before_interactions_are_allowed;
        logit_models[categories[0]].monotonic_constraints_ignore_interactions = monotonic_constraints_ignore_interactions;
        logit_models[categories[0]].early_stopping_rounds = early_stopping_rounds;
        logit_models[categories[0]].num_first_steps_with_linear_effects_only = num_first_steps_with_linear_effects_only;
        logit_models[categories[0]].penalty_for_non_linearity = penalty_for_non_linearity;
        logit_models[categories[0]].penalty_for_interactions = penalty_for_interactions;
        logit_models[categories[0]].max_terms = max_terms;
        logit_models[categories[0]].ridge_penalty = ridge_penalty;
        logit_models[categories[0]].preprocess = false;
        logit_models[categories[0]].validation_ratio = validation_ratio;
        logit_models[categories[0]].term_type = term_type;
        logit_models[categories[0]].interaction_knots = interaction_knots;
        logit_models[categories[0]].spline_degrees_of_freedom = spline_degrees_of_freedom_used;
        logit_models[categories[0]].interaction_degrees_of_freedom = interaction_degrees_of_freedom;
        logit_models[categories[0]].interaction_degrees_of_freedom_multiplier = interaction_degrees_of_freedom_multiplier;
        logit_models[categories[0]].time_limit = compute_time_limit_for_logit_model(1);
        logit_models[categories[0]].set_progress_callback(progress_callback);
        logit_models[categories[0]].fit_internal(X, create_response(y, categories[0]), sample_weight, X_names, cv_observations, prioritized_predictors_indexes,
                                                 monotonic_constraints, VectorXi(0), interaction_constraints, MatrixXd(0, 0), predictor_learning_rates,
                                                 predictor_penalties_for_non_linearity, predictor_penalties_for_interactions,
                                                 predictor_min_observations_in_split, interactions_without_main_effects);

        logit_models[categories[1]] = logit_models[categories[0]];
        invert_second_model_in_two_class_case(logit_models[categories[1]]);
    }
    else
    {
        size_t logit_models_fitted{0};
        for (auto &category : categories)
        {
            logit_models[category] = APLRRegressor(m, v, random_state, "binomial", "logit", n_jobs, cv_folds,
                                                   bins, verbosity, max_interaction_level, max_interactions, min_observations_in_split, ineligible_boosting_steps_added,
                                                   max_eligible_terms, 1.5, "default", 0.5);
            logit_models[category].boosting_steps_before_interactions_are_allowed = boosting_steps_before_interactions_are_allowed;
            logit_models[category].monotonic_constraints_ignore_interactions = monotonic_constraints_ignore_interactions;
            logit_models[category].early_stopping_rounds = early_stopping_rounds;
            logit_models[category].num_first_steps_with_linear_effects_only = num_first_steps_with_linear_effects_only;
            logit_models[category].penalty_for_non_linearity = penalty_for_non_linearity;
            logit_models[category].penalty_for_interactions = penalty_for_interactions;
            logit_models[category].max_terms = max_terms;
            logit_models[category].ridge_penalty = ridge_penalty;
            logit_models[category].preprocess = false;
            logit_models[category].validation_ratio = validation_ratio;
            logit_models[category].term_type = term_type;
            logit_models[category].interaction_knots = interaction_knots;
            logit_models[category].spline_degrees_of_freedom = spline_degrees_of_freedom_used;
            logit_models[category].interaction_degrees_of_freedom = interaction_degrees_of_freedom;
            logit_models[category].interaction_degrees_of_freedom_multiplier = interaction_degrees_of_freedom_multiplier;
            logit_models[category].time_limit = compute_time_limit_for_logit_model(categories.size() - logit_models_fitted);
            logit_models[category].set_progress_callback(progress_callback);
            logit_models[category].fit_internal(X, create_response(y, category), sample_weight, X_names, cv_observations, prioritized_predictors_indexes,
                                                monotonic_constraints, VectorXi(0), interaction_constraints, MatrixXd(0, 0), predictor_learning_rates,
                                                predictor_penalties_for_non_linearity, predictor_penalties_for_interactions,
                                                predictor_min_observations_in_split, interactions_without_main_effects);
            ++logit_models_fitted;
        }
    }
}

void APLRClassifier::fit(const CppDataFrame &X_df, const std::vector<std::string> &y, const VectorXd &sample_weight, const std::vector<std::string> &X_names_ignored,
                         const MatrixXi &cv_observations, const std::vector<size_t> &prioritized_predictors_indexes,
                         const std::vector<int> &monotonic_constraints, const std::vector<std::vector<size_t>> &interaction_constraints,
                         const std::vector<double> &predictor_learning_rates, const std::vector<double> &predictor_penalties_for_non_linearity,
                         const std::vector<double> &predictor_penalties_for_interactions,
                         const std::vector<double> &predictor_min_observations_in_split, const std::vector<std::vector<size_t>> &interactions_without_main_effects)
{
    start_fit_timer();
    std::pair<MatrixXd, std::vector<std::string>> preprocessed_data = preprocess ? preprocessor.fit_transform(X_df, sample_weight) : X_df.to_matrix();
    X_df.release_data_if_allowed();
    const MatrixXd &X{preprocessed_data.first};
    const std::vector<std::string> &X_names{preprocessed_data.second};
    if (preprocess)
        adjust_arguments_and_fit(X, y, sample_weight, X_names, cv_observations, prioritized_predictors_indexes, monotonic_constraints,
                                 interaction_constraints, predictor_learning_rates, predictor_penalties_for_non_linearity,
                                 predictor_penalties_for_interactions, predictor_min_observations_in_split, interactions_without_main_effects);
    else
    {
        APLRRegressor::throw_error_if_interactions_without_main_effects_are_invalid(static_cast<size_t>(X.cols()), interactions_without_main_effects);
        fit_internal(X, y, sample_weight, X_names, cv_observations, prioritized_predictors_indexes, monotonic_constraints,
                     interaction_constraints, predictor_learning_rates, predictor_penalties_for_non_linearity,
                     predictor_penalties_for_interactions, predictor_min_observations_in_split, interactions_without_main_effects);
    }
}

void APLRClassifier::initialize()
{
    logit_models.clear();
    categories.clear();
    unique_term_affiliations.clear();
    unique_term_affiliation_map.clear();
    base_predictors_in_each_unique_term_affiliation.clear();
    cv_observations.resize(0, 0);
}

void APLRClassifier::find_categories(const std::vector<std::string> &y)
{
    std::set<std::string> set_of_categories{get_unique_strings(y)};
    bool too_few_categories{set_of_categories.size() < MIN_CATEGORIES_IN_CLASSIFIER};
    if (too_few_categories)
        throw std::runtime_error("The number of categories must be at least " + std::to_string(MIN_CATEGORIES_IN_CLASSIFIER) + ".");

    categories.reserve(set_of_categories.size());
    for (auto &category : set_of_categories)
    {
        categories.push_back(category);
    }
}

VectorXd APLRClassifier::create_response(const std::vector<std::string> &y, const std::string &category)
{
    VectorXd response{VectorXd::Constant(y.size(), 0.0)};
    for (size_t i = 0; i < y.size(); ++i)
    {
        if (y[i] == category)
            response[i] = 1.0;
    }
    return response;
}

void APLRClassifier::define_cv_observations(const std::vector<std::string> &y, const MatrixXi &cv_observations_)
{
    APLRRegressor aplr_regressor{APLRRegressor(m, v, random_state, "binomial", "logit", n_jobs, cv_folds,
                                               bins, verbosity, max_interaction_level, max_interactions, min_observations_in_split, ineligible_boosting_steps_added,
                                               max_eligible_terms, 1.5, "default", 0.5)};
    aplr_regressor.validation_ratio = validation_ratio;
    VectorXd y_dummy_vector{VectorXd(y.size())};
    cv_observations = aplr_regressor.preprocess_cv_observations(cv_observations_, y_dummy_vector);
}

// All logit models get the same, based on the distribution of all categories
double APLRClassifier::determine_spline_degrees_of_freedom(const std::vector<std::string> &y, const VectorXd &sample_weight, const MatrixXi &cv_observations)
{
    if (term_type != "spline")
        return spline_degrees_of_freedom;
    VectorXd category_indexes(y.size());
    for (size_t i = 0; i < y.size(); ++i)
        category_indexes[i] = static_cast<double>(std::lower_bound(categories.begin(), categories.end(), y[i]) - categories.begin());
    APLRRegressor aplr_regressor;
    aplr_regressor.term_type = term_type;
    aplr_regressor.spline_degrees_of_freedom = spline_degrees_of_freedom;
    aplr_regressor.determine_degrees_of_freedom(category_indexes, sample_weight, cv_observations);
    return aplr_regressor.spline_degrees_of_freedom_used;
}

void APLRClassifier::invert_second_model_in_two_class_case(APLRRegressor &second_model)
{
    second_model.intercept = -second_model.intercept;
    for (Term &term : second_model.terms)
    {
        term.coefficient = -term.coefficient;
    }
    for (double &coefficient : second_model.term_coefficients)
    {
        coefficient = -coefficient;
    }
    const double min_in_first_model{second_model.min_training_prediction_or_response};
    second_model.min_training_prediction_or_response = 1.0 - second_model.max_training_prediction_or_response;
    second_model.max_training_prediction_or_response = 1.0 - min_in_first_model;
    for (VectorXd &predictions : second_model.cv_validation_predictions_all_folds)
        predictions = 1.0 - predictions.array();
    for (VectorXd &response : second_model.cv_y_all_folds)
        response = 1.0 - response.array();
}

void APLRClassifier::calculate_unique_term_affiliations()
{
    size_t number_of_term_affiliations{0};
    for (std::string &category : categories)
    {
        number_of_term_affiliations += logit_models[category].number_of_unique_term_affiliations;
    }
    std::vector<std::string> term_affiliations;
    term_affiliations.reserve(number_of_term_affiliations);
    size_t counter{0};
    for (std::string &category : categories)
    {
        for (auto &affiliation : logit_models[category].unique_term_affiliations)
        {
            term_affiliations.push_back(affiliation);
            ++counter;
        }
    }
    unique_term_affiliations = get_unique_strings_as_vector(term_affiliations);
    for (size_t i = 0; i < unique_term_affiliations.size(); ++i)
    {
        unique_term_affiliation_map[unique_term_affiliations[i]] = i;
    }
    base_predictors_in_each_unique_term_affiliation.resize(unique_term_affiliation_map.size());
    std::vector<std::set<size_t>> base_predictors_in_each_unique_term_affiliation_set(unique_term_affiliation_map.size());
    for (std::string &category : categories)
    {
        for (auto &term : logit_models[category].terms)
        {
            std::vector<size_t> unique_base_terms_for_this_term{term.get_unique_base_terms_used_in_this_term()};
            base_predictors_in_each_unique_term_affiliation_set[unique_term_affiliation_map[term.predictor_affiliation]].insert(unique_base_terms_for_this_term.begin(), unique_base_terms_for_this_term.end());
        }
    }
    for (size_t i = 0; i < base_predictors_in_each_unique_term_affiliation_set.size(); ++i)
    {
        base_predictors_in_each_unique_term_affiliation[i] = std::vector<size_t>(base_predictors_in_each_unique_term_affiliation_set[i].begin(), base_predictors_in_each_unique_term_affiliation_set[i].end());
    }
}

void APLRClassifier::calculate_validation_metrics()
{
    double category_weight{1.0 / static_cast<double>(categories.size())};
    Eigen::Index rows{term_type == "spline" ? 0 : static_cast<Eigen::Index>(m)}; // Differs between categories when using splines
    for (std::string &category : categories)
        rows = std::max(rows, logit_models[category].validation_error_steps.rows());
    validation_error_steps = MatrixXd::Constant(rows, cv_observations.cols(), 0.0);
    cv_error = 0.0;
    feature_importance = VectorXd::Constant(unique_term_affiliations.size(), 0.0);
    for (std::string &category : categories)
    {
        cv_error += logit_models[category].get_cv_error() * category_weight;
        const MatrixXd &category_errors{logit_models[category].validation_error_steps};
        validation_error_steps.topRows(category_errors.rows()) += category_errors * category_weight;
        validation_error_steps.bottomRows(rows - category_errors.rows()).setConstant(std::numeric_limits<double>::infinity());
        for (auto &affiliation : logit_models[category].unique_term_affiliations)
        {
            size_t feature_number_in_classifier{unique_term_affiliation_map[affiliation]};
            size_t feature_number_in_logit_model{logit_models[category].unique_term_affiliation_map[affiliation]};
            feature_importance[feature_number_in_classifier] += logit_models[category].get_feature_importance()[feature_number_in_logit_model] * category_weight;
        }
    }
}

void APLRClassifier::cleanup_after_fit()
{
    cv_observations.resize(0, 0);
}

void APLRClassifier::throw_error_if_not_fitted()
{
    if (categories.empty())
    {
        throw std::runtime_error("This APLRClassifier instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.");
    }
}

// Calls the function with preprocessed data, without copying the data when that is unnecessary
template <typename Function>
auto APLRClassifier::use_preprocessed_data(const MatrixXd &X, const Function &function)
{
    if (!preprocess || preprocessor.transform_would_return_an_equal_matrix(X))
        return function(X);
    const MatrixXd X_transformed{preprocessor.transform(X).first};
    return function(X_transformed);
}

template <typename Function>
auto APLRClassifier::use_preprocessed_data(const CppDataFrame &X_df, const Function &function)
{
    const MatrixXd X{preprocess ? preprocessor.transform(X_df).first : X_df.to_matrix().first};
    X_df.release_data_if_allowed();
    return function(X);
}

MatrixXd APLRClassifier::predict_class_probabilities(const MatrixXd &X, bool cap_predictions_to_minmax_in_training)
{
    return use_preprocessed_data(X, [&](const MatrixXd &X_used)
                                 { return predict_class_probabilities_internal(X_used, cap_predictions_to_minmax_in_training); });
}

MatrixXd APLRClassifier::predict_class_probabilities_internal(const MatrixXd &X, bool cap_predictions_to_minmax_in_training)
{
    throw_error_if_not_fitted();
    MatrixXd predictions{MatrixXd::Constant(X.rows(), categories.size(), 0.0)};
    for (size_t i = 0; i < categories.size(); ++i)
    {
        predictions.col(i) = logit_models[categories[i]].predict_internal(X, cap_predictions_to_minmax_in_training);
    }

    for (size_t row = 0; row < predictions.rows(); ++row)
    {
        double rowsum{predictions.row(row).sum()};
        for (size_t col = 0; col < predictions.cols(); ++col)
        {
            predictions.row(row)[col] /= rowsum;
        }
    }

    return predictions;
}

std::vector<std::string> APLRClassifier::predict(const MatrixXd &X, bool cap_predictions_to_minmax_in_training)
{
    return use_preprocessed_data(X, [&](const MatrixXd &X_used)
                                 { return predict_internal(X_used, cap_predictions_to_minmax_in_training); });
}

std::vector<std::string> APLRClassifier::predict_internal(const MatrixXd &X, bool cap_predictions_to_minmax_in_training)
{
    throw_error_if_not_fitted();
    std::vector<std::string> predictions(X.rows());
    MatrixXd predicted_class_probabilities{predict_class_probabilities_internal(X, cap_predictions_to_minmax_in_training)};
    for (size_t row = 0; row < predicted_class_probabilities.rows(); ++row)
    {
        size_t best_category_index;
        predicted_class_probabilities.row(row).maxCoeff(&best_category_index);
        predictions[row] = categories[best_category_index];
    }

    return predictions;
}

MatrixXd APLRClassifier::predict_class_probabilities(const CppDataFrame &X_df, bool cap_predictions_to_minmax_in_training)
{
    return use_preprocessed_data(X_df, [&](const MatrixXd &X_used)
                                 { return predict_class_probabilities_internal(X_used, cap_predictions_to_minmax_in_training); });
}

std::vector<std::string> APLRClassifier::predict(const CppDataFrame &X_df, bool cap_predictions_to_minmax_in_training)
{
    return use_preprocessed_data(X_df, [&](const MatrixXd &X_used)
                                 { return predict_internal(X_used, cap_predictions_to_minmax_in_training); });
}

MatrixXd APLRClassifier::calculate_local_feature_contribution(const MatrixXd &X, bool cap_predictions_to_minmax_in_training)
{
    return use_preprocessed_data(X, [&](const MatrixXd &X_used)
                                 { return calculate_local_feature_contribution_internal(X_used, cap_predictions_to_minmax_in_training); });
}

MatrixXd APLRClassifier::calculate_local_feature_contribution_internal(const MatrixXd &X, bool cap_predictions_to_minmax_in_training)
{
    throw_error_if_not_fitted();
    MatrixXd output{MatrixXd::Constant(X.rows(), unique_term_affiliations.size(), 0)};
    std::vector<std::string> predictions{predict_internal(X, cap_predictions_to_minmax_in_training)};
    for (size_t row = 0; row < predictions.size(); ++row)
    {
        VectorXd local_feature_contribution_from_logit_model{logit_models[predictions[row]].calculate_local_feature_contribution_internal(X.row(row), cap_predictions_to_minmax_in_training).row(0)};
        for (auto &affiliation : logit_models[predictions[row]].unique_term_affiliations)
        {
            size_t feature_number_in_classifier{unique_term_affiliation_map[affiliation]};
            size_t feature_number_in_logit_model{logit_models[predictions[row]].unique_term_affiliation_map[affiliation]};
            output.col(feature_number_in_classifier)[row] = local_feature_contribution_from_logit_model[feature_number_in_logit_model];
        }
    }

    return output;
}

MatrixXd APLRClassifier::calculate_local_feature_contribution(const CppDataFrame &X_df, bool cap_predictions_to_minmax_in_training)
{
    return use_preprocessed_data(X_df, [&](const MatrixXd &X_used)
                                 { return calculate_local_feature_contribution_internal(X_used, cap_predictions_to_minmax_in_training); });
}

std::vector<std::string> APLRClassifier::get_categories()
{
    return categories;
}

APLRRegressor APLRClassifier::get_logit_model(const std::string &category)
{
    bool category_does_not_exist{true};
    for (auto &available_category : categories)
    {
        if (category == available_category)
        {
            category_does_not_exist = false;
            break;
        }
    }
    if (category_does_not_exist)
        throw std::runtime_error("Invalid category provided.");

    APLRRegressor model = logit_models[category];
    model.set_progress_callback(progress_callback);
    // The returned model receives the same type of data as the classifier
    model.preprocessor = preprocessor;
    model.preprocess = preprocess;
    return model;
}

MatrixXd APLRClassifier::get_validation_error_steps()
{
    return validation_error_steps;
}

double APLRClassifier::get_cv_error()
{
    return cv_error;
}

VectorXd APLRClassifier::get_feature_importance()
{
    return feature_importance;
}

std::vector<std::string> APLRClassifier::get_unique_term_affiliations()
{
    return unique_term_affiliations;
}

std::vector<std::vector<size_t>> APLRClassifier::get_base_predictors_in_each_unique_term_affiliation()
{
    return base_predictors_in_each_unique_term_affiliation;
}

void APLRClassifier::clear_cv_results()
{
    throw_error_if_not_fitted();
    for (auto &pair : logit_models)
    {
        pair.second.clear_cv_results();
    }
}

void APLRClassifier::set_progress_callback(const std::function<void(const std::string &)> &callback)
{
    progress_callback = callback;
    for (auto &pair : logit_models)
    {
        pair.second.set_progress_callback(callback);
    }
}

void APLRClassifier::clear_progress_callback()
{
    progress_callback = nullptr;
    for (auto &pair : logit_models)
    {
        pair.second.clear_progress_callback();
    }
}

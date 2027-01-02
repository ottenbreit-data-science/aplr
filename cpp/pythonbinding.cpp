#include <iostream>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>
#include <pybind11/eigen.h>
#include <pybind11/iostream.h>
#include <pybind11/functional.h>
#include "CppDataFrame.h"
#include "MedianImputer.h"
#include "OneHotEncoder.h"
#include "APLRRegressor.h"
#include "APLRClassifier.h"

namespace py = pybind11;

std::function<double(VectorXd, VectorXd, VectorXd, VectorXi, MatrixXd)> empty_calculate_custom_validation_error_function = {};
std::function<double(VectorXd, VectorXd, VectorXd, VectorXi, MatrixXd)> empty_calculate_custom_loss_function = {};
std::function<VectorXd(VectorXd, VectorXd, VectorXi, MatrixXd)> empty_calculate_custom_negative_gradient_function = {};
std::function<VectorXd(VectorXd)> empty_calculate_custom_transform_linear_predictor_to_predictions_function = {};
std::function<VectorXd(VectorXd)> empty_calculate_custom_differentiate_predictions_wrt_linear_predictor_function = {};
std::function<VectorXd(VectorXd, VectorXd, VectorXi, MatrixXd)> empty_calculate_custom_hessian_function = {};
std::function<VectorXd(VectorXd)> empty_calculate_custom_differentiate2_predictions_wrt_linear_predictor_function = {};

PYBIND11_MODULE(aplr_cpp, m)
{
    // CppDataFrame bindings
    py::class_<CppDataFrame, std::unique_ptr<CppDataFrame>>(m, "CppDataFrame", py::module_local())
        .def(py::init<>())
        .def("add_numeric_column", [](CppDataFrame &self, const std::string &name, const Eigen::Ref<const Eigen::VectorXd, 0, Eigen::InnerStride<>> &col)
             {
            std::vector<double> std_col(col.begin(), col.end());
            self.add_column(name, std::move(std_col)); }, py::arg("name"), py::arg("data"))
        .def("add_categorical_column", py::overload_cast<const std::string &, std::vector<std::string> &&>(&CppDataFrame::add_column), py::arg("name"), py::arg("data"))
        .def("get_numeric_column", &CppDataFrame::get_numeric_column, py::arg("name"))
        .def("get_column_names_in_order", &CppDataFrame::get_column_names_in_order)
        .def("get_num_rows", &CppDataFrame::get_num_rows)
        .def("allow_release_of_data", &CppDataFrame::allow_release_of_data)
        .def("empty", &CppDataFrame::empty)
        .def_static("from_matrix", &CppDataFrame::from_matrix, py::arg("matrix"), py::arg("column_names") = std::vector<std::string>());

    // MedianImputer bindings
    py::class_<MedianImputer<double>>(m, "MedianImputer", py::module_local())
        .def(py::init<>())
        .def("fit", py::overload_cast<const std::vector<double> &, const std::vector<double> &>(&MedianImputer<double>::fit), py::arg("data"), py::arg("sample_weight"))
        .def("transform", py::overload_cast<const std::vector<double> &>(&MedianImputer<double>::transform, py::const_), py::arg("data"))
        .def_readwrite("median_", &MedianImputer<double>::median_)
        .def_readwrite("had_nans_in_fit_", &MedianImputer<double>::had_nans_in_fit_)
        .def(py::pickle(
            [](const MedianImputer<double> &a)
            {
                return py::make_tuple(a.median_, a.had_nans_in_fit_);
            },
            [](py::tuple t)
            {
                if (t.size() != 2)
                    throw std::runtime_error("Invalid MedianImputer state!");
                MedianImputer<double> imputer;
                imputer.median_ = t[0].cast<double>();
                imputer.had_nans_in_fit_ = t[1].cast<bool>();
                return imputer;
            }));

    // OneHotEncoder bindings
    py::class_<OneHotEncoder>(m, "OneHotEncoder", py::module_local())
        .def(py::init<>())
        .def("fit", &OneHotEncoder::fit, py::arg("data"))
        .def("transform", py::overload_cast<const std::vector<std::string> &>(&OneHotEncoder::transform, py::const_), py::arg("data"))
        .def("get_categories", &OneHotEncoder::get_categories)
        .def_readwrite("categories_", &OneHotEncoder::categories_)
        .def_readwrite("category_map_", &OneHotEncoder::category_map_)
        .def(py::pickle(
            [](const OneHotEncoder &a)
            {
                return py::make_tuple(a.categories_, a.category_map_);
            },
            [](py::tuple t)
            {
                if (t.size() != 2)
                    throw std::runtime_error("Invalid OneHotEncoder state!");
                OneHotEncoder encoder;
                encoder.categories_ = t[0].cast<std::vector<std::string>>();
                encoder.category_map_ = t[1].cast<std::map<std::string, size_t>>();
                return encoder;
            }));

    // Preprocessor bindings
    py::class_<Preprocessor>(m, "Preprocessor", py::module_local())
        .def(py::init<>())
        .def("fit", py::overload_cast<const CppDataFrame &, const Eigen::VectorXd &>(&Preprocessor::fit), py::arg("df"), py::arg("sample_weight"))
        .def("fit", py::overload_cast<const Eigen::MatrixXd &, const Eigen::VectorXd &, const std::vector<std::string> &>(&Preprocessor::fit), py::arg("matrix"), py::arg("sample_weight"), py::arg("column_names") = std::vector<std::string>())
        .def("transform", py::overload_cast<const CppDataFrame &>(&Preprocessor::transform, py::const_), py::arg("df"))
        .def("transform", py::overload_cast<const Eigen::MatrixXd &, const std::vector<std::string> &>(&Preprocessor::transform, py::const_), py::arg("matrix"), py::arg("column_names") = std::vector<std::string>())
        .def("fit_transform", py::overload_cast<const CppDataFrame &, const Eigen::VectorXd &>(&Preprocessor::fit_transform), py::arg("df"), py::arg("sample_weight"))
        .def("fit_transform", py::overload_cast<const Eigen::MatrixXd &, const Eigen::VectorXd &, const std::vector<std::string> &>(&Preprocessor::fit_transform), py::arg("matrix"), py::arg("sample_weight"), py::arg("column_names") = std::vector<std::string>())
        .def("is_fitted", &Preprocessor::is_fitted)
        .def("get_original_column_names", &Preprocessor::get_original_column_names)
        .def_readwrite("numeric_imputers_", &Preprocessor::numeric_imputers_)
        .def_readwrite("one_hot_encoders_", &Preprocessor::one_hot_encoders_)
        .def_readwrite("numeric_cols_", &Preprocessor::numeric_cols_)
        .def_readwrite("categorical_cols_", &Preprocessor::categorical_cols_)
        .def_readwrite("original_column_names_", &Preprocessor::original_column_names_)
        .def("get_transformed_column_names", &Preprocessor::get_transformed_column_names)
        .def_readwrite("final_column_names_", &Preprocessor::final_column_names_)
        .def_readwrite("is_fitted_", &Preprocessor::is_fitted_)
        .def(py::pickle(
            [](const Preprocessor &a)
            {
                return py::make_tuple(a.numeric_imputers_, a.one_hot_encoders_, a.numeric_cols_, a.categorical_cols_, a.final_column_names_, a.original_column_names_, a.is_fitted_);
            },
            [](py::tuple t)
            {
                if (t.size() != 7)
                    throw std::runtime_error("Invalid Preprocessor state!");
                Preprocessor p;
                p.numeric_imputers_ = t[0].cast<std::map<std::string, MedianImputer<double>>>();
                p.one_hot_encoders_ = t[1].cast<std::map<std::string, OneHotEncoder>>();
                p.numeric_cols_ = t[2].cast<std::vector<std::string>>();
                p.categorical_cols_ = t[3].cast<std::vector<std::string>>();
                p.final_column_names_ = t[4].cast<std::vector<std::string>>();
                p.original_column_names_ = t[5].cast<std::vector<std::string>>();
                p.is_fitted_ = t[6].cast<bool>();
                return p;
            }));

    py::class_<APLRRegressor>(m, "APLRRegressor", py::module_local())
        .def(py::init<int &, double &, int &, std::string &, std::string &, int &, int &, int &, int &, int &, int &, double &, int &, int &, double &, std::string &,
                      double &, std::function<double(const VectorXd &y, const VectorXd &predictions, const VectorXd &sample_weight, const VectorXi &group, const MatrixXd &other_data)> &,
                      std::function<double(const VectorXd &y, const VectorXd &predictions, const VectorXd &sample_weight, const VectorXi &group, const MatrixXd &other_data)> &,
                      std::function<VectorXd(const VectorXd &y, const VectorXd &predictions, const VectorXi &group, const MatrixXd &other_data)> &,
                      std::function<VectorXd(const VectorXd &linear_predictor)> &, std::function<VectorXd(const VectorXd &linear_predictor)> &,
                      int &, bool &, int &, int &, int &, int &, double &, double &, int &, double &, bool &, bool &, bool &, double &,
                      std::function<VectorXd(const VectorXd &y, const VectorXd &predictions, const VectorXi &group, const MatrixXd &other_data)> &,
                      std::function<VectorXd(const VectorXd &linear_predictor)> &, double &>(),
             py::arg("m") = 10000, py::arg("v") = 0.5, py::arg("random_state") = 0, py::arg("loss_function") = "mse", py::arg("link_function") = "identity",
             py::arg("n_jobs") = 0, py::arg("cv_folds") = 5,
             py::arg("bins") = 300, py::arg("verbosity") = 0,
             py::arg("max_interaction_level") = 1, py::arg("max_interactions") = 100000, py::arg("min_observations_in_split") = 0.3,
             py::arg("ineligible_boosting_steps_added") = 15, py::arg("max_eligible_terms") = 7,
             py::arg("dispersion_parameter") = 1.5,
             py::arg("validation_tuning_metric") = "default",
             py::arg("quantile") = 0.5,
             py::arg("calculate_custom_validation_error_function") = empty_calculate_custom_validation_error_function,
             py::arg("calculate_custom_loss_function") = empty_calculate_custom_loss_function,
             py::arg("calculate_custom_negative_gradient_function") = empty_calculate_custom_negative_gradient_function,
             py::arg("calculate_custom_transform_linear_predictor_to_predictions_function") = empty_calculate_custom_transform_linear_predictor_to_predictions_function,
             py::arg("calculate_custom_differentiate_predictions_wrt_linear_predictor_function") = empty_calculate_custom_differentiate_predictions_wrt_linear_predictor_function,
             py::arg("boosting_steps_before_interactions_are_allowed") = 0,
             py::arg("monotonic_constraints_ignore_interactions") = false,
             py::arg("group_mse_by_prediction_bins") = 10, py::arg("group_mse_cycle_min_obs_in_bin") = 30,
             py::arg("early_stopping_rounds") = 200, py::arg("num_first_steps_with_linear_effects_only") = 0,
             py::arg("penalty_for_non_linearity") = 0.0, py::arg("penalty_for_interactions") = 0.5, py::arg("max_terms") = 0,
             py::arg("ridge_penalty") = 0.0001, py::arg("mean_bias_correction") = false, py::arg("faster_convergence") = true,
             py::arg("preprocess") = true, py::arg("validation_ratio") = std::numeric_limits<double>::quiet_NaN(),
             py::arg("calculate_custom_hessian_function") = empty_calculate_custom_hessian_function,
             py::arg("calculate_custom_differentiate2_predictions_wrt_linear_predictor_function") = empty_calculate_custom_differentiate2_predictions_wrt_linear_predictor_function,
             py::arg("time_limit") = std::numeric_limits<double>::quiet_NaN())
        .def("fit", py::overload_cast<const Eigen::MatrixXd &, const Eigen::VectorXd &, const Eigen::VectorXd &, const std::vector<std::string> &, const Eigen::MatrixXi &, const std::vector<size_t> &, const std::vector<int> &, const Eigen::VectorXi &, const std::vector<std::vector<size_t>> &, const Eigen::MatrixXd &, const std::vector<double> &, const std::vector<double> &, const std::vector<double> &, const std::vector<double> &, const std::vector<std::vector<size_t>> &>(&APLRRegressor::fit), py::arg("X"), py::arg("y"), py::arg("sample_weight") = VectorXd(0), py::arg("X_names") = std::vector<std::string>(),
             py::arg("cv_observations") = MatrixXd(0, 0), py::arg("prioritized_predictors_indexes") = std::vector<size_t>(),
             py::arg("monotonic_constraints") = std::vector<int>(), py::arg("group") = VectorXi(0),
             py::arg("interaction_constraints") = std::vector<std::vector<size_t>>(), py::arg("other_data") = MatrixXd(0, 0),
             py::arg("predictor_learning_rates") = std::vector<double>(),
             py::arg("predictor_penalties_for_non_linearity") = std::vector<double>(),
             py::arg("predictor_penalties_for_interactions") = std::vector<double>(),
             py::arg("predictor_min_observations_in_split") = std::vector<double>(),
             py::arg("interactions_without_main_effects") = std::vector<std::vector<size_t>>())
        .def("fit", py::overload_cast<const CppDataFrame &, const VectorXd &, const VectorXd &, const std::vector<std::string> &, const MatrixXi &, const std::vector<size_t> &, const std::vector<int> &, const VectorXi &, const std::vector<std::vector<size_t>> &, const MatrixXd &, const std::vector<double> &, const std::vector<double> &, const std::vector<double> &, const std::vector<double> &, const std::vector<std::vector<size_t>> &>(&APLRRegressor::fit), py::arg("X_df"), py::arg("y"), py::arg("sample_weight") = VectorXd(0), py::arg("X_names") = std::vector<std::string>(),
             py::arg("cv_observations") = MatrixXd(0, 0), py::arg("prioritized_predictors_indexes") = std::vector<size_t>(),
             py::arg("monotonic_constraints") = std::vector<int>(), py::arg("group") = VectorXi(0),
             py::arg("interaction_constraints") = std::vector<std::vector<size_t>>(), py::arg("other_data") = MatrixXd(0, 0),
             py::arg("predictor_learning_rates") = std::vector<double>(),
             py::arg("predictor_penalties_for_non_linearity") = std::vector<double>(),
             py::arg("predictor_penalties_for_interactions") = std::vector<double>(),
             py::arg("predictor_min_observations_in_split") = std::vector<double>(),
             py::arg("interactions_without_main_effects") = std::vector<std::vector<size_t>>())
        .def("predict", py::overload_cast<const Eigen::MatrixXd &, bool>(&APLRRegressor::predict), py::arg("X"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("set_term_names", &APLRRegressor::set_term_names, py::arg("X_names"))
        .def("calculate_feature_importance", py::overload_cast<const Eigen::MatrixXd &, const Eigen::VectorXd &, bool>(&APLRRegressor::calculate_feature_importance), py::arg("X"), py::arg("sample_weight") = VectorXd(0), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_term_importance", py::overload_cast<const Eigen::MatrixXd &, const Eigen::VectorXd &, bool>(&APLRRegressor::calculate_term_importance), py::arg("X"), py::arg("sample_weight") = VectorXd(0), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_local_feature_contribution", py::overload_cast<const Eigen::MatrixXd &, bool>(&APLRRegressor::calculate_local_feature_contribution), py::arg("X"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_local_term_contribution", py::overload_cast<const Eigen::MatrixXd &, bool>(&APLRRegressor::calculate_local_term_contribution), py::arg("X"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_local_contribution_from_selected_terms", py::overload_cast<const Eigen::MatrixXd &, const std::vector<size_t> &, bool>(&APLRRegressor::calculate_local_contribution_from_selected_terms), py::arg("X"), py::arg("predictor_indexes"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_terms", py::overload_cast<const Eigen::MatrixXd &, bool>(&APLRRegressor::calculate_terms), py::arg("X"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("predict", py::overload_cast<const CppDataFrame &, bool>(&APLRRegressor::predict), py::arg("X_df"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_feature_importance", py::overload_cast<const CppDataFrame &, const VectorXd &, bool>(&APLRRegressor::calculate_feature_importance), py::arg("X_df"), py::arg("sample_weight") = VectorXd(0), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_term_importance", py::overload_cast<const CppDataFrame &, const VectorXd &, bool>(&APLRRegressor::calculate_term_importance), py::arg("X_df"), py::arg("sample_weight") = VectorXd(0), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_local_feature_contribution", py::overload_cast<const CppDataFrame &, bool>(&APLRRegressor::calculate_local_feature_contribution), py::arg("X_df"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_local_term_contribution", py::overload_cast<const CppDataFrame &, bool>(&APLRRegressor::calculate_local_term_contribution), py::arg("X_df"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_local_contribution_from_selected_terms", py::overload_cast<const CppDataFrame &, const std::vector<size_t> &, bool>(&APLRRegressor::calculate_local_contribution_from_selected_terms), py::arg("X_df"), py::arg("predictor_indexes"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_terms", py::overload_cast<const CppDataFrame &, bool>(&APLRRegressor::calculate_terms), py::arg("X_df"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("get_term_names", &APLRRegressor::get_term_names)
        .def("get_term_affiliations", &APLRRegressor::get_term_affiliations)
        .def("get_unique_term_affiliations", &APLRRegressor::get_unique_term_affiliations)
        .def("get_base_predictors_in_each_unique_term_affiliation", &APLRRegressor::get_base_predictors_in_each_unique_term_affiliation)
        .def("get_term_coefficients", &APLRRegressor::get_term_coefficients)
        .def("get_validation_error_steps", &APLRRegressor::get_validation_error_steps)
        .def("get_feature_importance", &APLRRegressor::get_feature_importance)
        .def("get_term_importance", &APLRRegressor::get_term_importance)
        .def("get_term_main_predictor_indexes", &APLRRegressor::get_term_main_predictor_indexes)
        .def("get_term_interaction_levels", &APLRRegressor::get_term_interaction_levels)
        .def("get_intercept", &APLRRegressor::get_intercept)
        .def("get_optimal_m", &APLRRegressor::get_optimal_m)
        .def("get_validation_tuning_metric", &APLRRegressor::get_validation_tuning_metric)
        .def("get_main_effect_shape", &APLRRegressor::get_main_effect_shape, py::arg("predictor_index"),
             py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("get_unique_term_affiliation_shape", &APLRRegressor::get_unique_term_affiliation_shape, py::arg("unique_term_affiliation"),
             py::arg("max_rows_before_sampling") = 500000, py::arg("additional_points") = 250, py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("get_cv_error", &APLRRegressor::get_cv_error)
        .def("get_num_cv_folds", &APLRRegressor::get_num_cv_folds)
        .def("set_intercept", &APLRRegressor::set_intercept, py::arg("value"))
        .def("remove_provided_custom_functions", &APLRRegressor::remove_provided_custom_functions)
        .def("set_progress_callback", &APLRRegressor::set_progress_callback, py::arg("callback"))
        .def("clear_progress_callback", &APLRRegressor::clear_progress_callback)
        .def("get_cv_validation_predictions", &APLRRegressor::get_cv_validation_predictions, py::arg("fold_index"))
        .def("get_cv_y", &APLRRegressor::get_cv_y, py::arg("fold_index"))
        .def("get_cv_sample_weight", &APLRRegressor::get_cv_sample_weight, py::arg("fold_index"))
        .def("get_cv_validation_indexes", &APLRRegressor::get_cv_validation_indexes, py::arg("fold_index"))
        .def("clear_cv_results", &APLRRegressor::clear_cv_results)
        .def_readwrite("intercept", &APLRRegressor::intercept)
        .def_readwrite("m", &APLRRegressor::m)
        .def_readwrite("m_optimal", &APLRRegressor::m_optimal)
        .def_readwrite("v", &APLRRegressor::v)
        .def_readwrite("max_interaction_level", &APLRRegressor::max_interaction_level)
        .def_readwrite("max_interactions", &APLRRegressor::max_interactions)
        .def_readwrite("min_observations_in_split", &APLRRegressor::min_observations_in_split)
        .def_readwrite("interactions_eligible", &APLRRegressor::interactions_eligible)
        .def_readwrite("loss_function", &APLRRegressor::loss_function)
        .def_readwrite("link_function", &APLRRegressor::link_function)
        .def_readwrite("cv_folds", &APLRRegressor::cv_folds)
        .def_readwrite("validation_error_steps", &APLRRegressor::validation_error_steps)
        .def_readwrite("n_jobs", &APLRRegressor::n_jobs)
        .def_readwrite("random_state", &APLRRegressor::random_state)
        .def_readwrite("bins", &APLRRegressor::bins)
        .def_readwrite("verbosity", &APLRRegressor::verbosity)
        .def_readwrite("term_names", &APLRRegressor::term_names)
        .def_readwrite("term_affiliations", &APLRRegressor::term_affiliations)
        .def_readwrite("unique_term_affiliations", &APLRRegressor::unique_term_affiliations)
        .def_readwrite("unique_term_affiliation_map", &APLRRegressor::unique_term_affiliation_map)
        .def_readwrite("base_predictors_in_each_unique_term_affiliation", &APLRRegressor::base_predictors_in_each_unique_term_affiliation)
        .def_readwrite("term_coefficients", &APLRRegressor::term_coefficients)
        .def_readwrite("terms", &APLRRegressor::terms)
        .def_readwrite("ineligible_boosting_steps_added", &APLRRegressor::ineligible_boosting_steps_added)
        .def_readwrite("max_eligible_terms", &APLRRegressor::max_eligible_terms)
        .def_readwrite("number_of_base_terms", &APLRRegressor::number_of_base_terms)
        .def_readwrite("number_of_unique_term_affiliations", &APLRRegressor::number_of_unique_term_affiliations)
        .def_readwrite("feature_importance", &APLRRegressor::feature_importance)
        .def_readwrite("term_importance", &APLRRegressor::term_importance)
        .def_readwrite("term_main_predictor_indexes", &APLRRegressor::term_main_predictor_indexes)
        .def_readwrite("term_interaction_levels", &APLRRegressor::term_interaction_levels)
        .def_readwrite("dispersion_parameter", &APLRRegressor::dispersion_parameter)
        .def_readwrite("min_training_prediction_or_response", &APLRRegressor::min_training_prediction_or_response)
        .def_readwrite("max_training_prediction_or_response", &APLRRegressor::max_training_prediction_or_response)
        .def_readwrite("validation_tuning_metric", &APLRRegressor::validation_tuning_metric)
        .def_readwrite("quantile", &APLRRegressor::quantile)
        .def_readwrite("calculate_custom_validation_error_function", &APLRRegressor::calculate_custom_validation_error_function)
        .def_readwrite("calculate_custom_loss_function", &APLRRegressor::calculate_custom_loss_function)
        .def_readwrite("calculate_custom_negative_gradient_function", &APLRRegressor::calculate_custom_negative_gradient_function)
        .def_readwrite("calculate_custom_transform_linear_predictor_to_predictions_function", &APLRRegressor::calculate_custom_transform_linear_predictor_to_predictions_function)
        .def_readwrite("calculate_custom_differentiate_predictions_wrt_linear_predictor_function", &APLRRegressor::calculate_custom_differentiate_predictions_wrt_linear_predictor_function)
        .def_readwrite("boosting_steps_before_interactions_are_allowed", &APLRRegressor::boosting_steps_before_interactions_are_allowed)
        .def_readwrite("monotonic_constraints_ignore_interactions", &APLRRegressor::monotonic_constraints_ignore_interactions)
        .def_readwrite("group_mse_by_prediction_bins", &APLRRegressor::group_mse_by_prediction_bins)
        .def_readwrite("group_mse_cycle_min_obs_in_bin", &APLRRegressor::group_mse_cycle_min_obs_in_bin)
        .def_readwrite("cv_error", &APLRRegressor::cv_error)
        .def_readwrite("early_stopping_rounds", &APLRRegressor::early_stopping_rounds)
        .def_readwrite("num_first_steps_with_linear_effects_only", &APLRRegressor::num_first_steps_with_linear_effects_only)
        .def_readwrite("penalty_for_non_linearity", &APLRRegressor::penalty_for_non_linearity)
        .def_readwrite("penalty_for_interactions", &APLRRegressor::penalty_for_interactions)
        .def_readwrite("max_terms", &APLRRegressor::max_terms)
        .def_readwrite("min_predictor_values_in_training", &APLRRegressor::min_predictor_values_in_training)
        .def_readwrite("max_predictor_values_in_training", &APLRRegressor::max_predictor_values_in_training)
        .def_readwrite("ridge_penalty", &APLRRegressor::ridge_penalty)
        .def_readwrite("mean_bias_correction", &APLRRegressor::mean_bias_correction)
        .def_readwrite("faster_convergence", &APLRRegressor::faster_convergence)
        .def_readwrite("preprocessor", &APLRRegressor::preprocessor)
        .def_readwrite("preprocess", &APLRRegressor::preprocess)
        .def_readwrite("validation_ratio", &APLRRegressor::validation_ratio)
        .def_readwrite("time_limit", &APLRRegressor::time_limit)
        .def_readwrite("term_type", &APLRRegressor::term_type)
        .def_readwrite("interaction_knots", &APLRRegressor::interaction_knots)
        .def_readwrite("spline_degrees_of_freedom", &APLRRegressor::spline_degrees_of_freedom)
        .def_readwrite("interaction_degrees_of_freedom", &APLRRegressor::interaction_degrees_of_freedom)
        .def_readwrite("interaction_degrees_of_freedom_multiplier", &APLRRegressor::interaction_degrees_of_freedom_multiplier)
        .def_readonly("spline_degrees_of_freedom_used", &APLRRegressor::spline_degrees_of_freedom_used)
        .def_readonly("interaction_degrees_of_freedom_used", &APLRRegressor::interaction_degrees_of_freedom_used)
        .def_readwrite("calculate_custom_hessian_function", &APLRRegressor::calculate_custom_hessian_function)
        .def_readwrite("calculate_custom_differentiate2_predictions_wrt_linear_predictor_function", &APLRRegressor::calculate_custom_differentiate2_predictions_wrt_linear_predictor_function)
        .def(py::pickle(
            [](const APLRRegressor &a) { // __getstate__
                /* Return a tuple that fully encodes the state of the object */
                return py::make_tuple(a.m, a.v, a.random_state, a.loss_function, a.link_function, a.n_jobs, a.cv_folds, a.intercept, a.bins,
                                      a.verbosity, a.max_interaction_level, a.max_interactions, a.validation_error_steps, a.term_names, a.term_coefficients, a.terms,
                                      a.interactions_eligible, a.min_observations_in_split, a.ineligible_boosting_steps_added, a.max_eligible_terms,
                                      a.number_of_base_terms, a.feature_importance, a.dispersion_parameter, a.min_training_prediction_or_response,
                                      a.max_training_prediction_or_response, a.validation_tuning_metric, a.quantile, a.m_optimal,
                                      a.boosting_steps_before_interactions_are_allowed,
                                      a.monotonic_constraints_ignore_interactions, a.group_mse_by_prediction_bins,
                                      a.group_mse_cycle_min_obs_in_bin, a.cv_error, a.term_importance, a.term_main_predictor_indexes,
                                      a.term_interaction_levels, a.early_stopping_rounds, a.num_first_steps_with_linear_effects_only,
                                      a.penalty_for_non_linearity, a.penalty_for_interactions, a.max_terms,
                                      a.min_predictor_values_in_training, a.max_predictor_values_in_training,
                                      a.term_affiliations, a.number_of_unique_term_affiliations, a.unique_term_affiliations,
                                      a.unique_term_affiliation_map, a.base_predictors_in_each_unique_term_affiliation, a.ridge_penalty,
                                      a.mean_bias_correction, a.faster_convergence, a.cv_validation_predictions_all_folds,
                                      a.cv_y_all_folds, a.cv_sample_weight_all_folds, a.cv_validation_indexes_all_folds, a.preprocessor, a.preprocess,
                                      a.validation_ratio, a.time_limit, a.term_type, a.interaction_knots, a.spline_degrees_of_freedom, a.interaction_degrees_of_freedom,
                                      a.interaction_degrees_of_freedom_multiplier, a.spline_degrees_of_freedom_used, a.interaction_degrees_of_freedom_used);
            },
            [](py::tuple t) { // __setstate__
                if (t.size() < 48)
                    throw std::runtime_error("The pickled APLRRegressor is too old. The oldest compatible version is 10.6.1.");

                /* Create a new C++ instance */
                size_t m = t[0].cast<size_t>();
                double v = t[1].cast<double>();
                uint_fast32_t random_state = t[2].cast<uint_fast32_t>();
                std::string loss_function = t[3].cast<std::string>();
                std::string link_function = t[4].cast<std::string>();
                size_t n_jobs = t[5].cast<size_t>();
                size_t cv_folds = t[6].cast<size_t>();
                double intercept = t[7].cast<double>();
                size_t bins = t[8].cast<size_t>();
                size_t verbosity = t[9].cast<size_t>();
                size_t max_interaction_level = t[10].cast<size_t>();
                size_t max_interactions = t[11].cast<size_t>();
                MatrixXd validation_error_steps = t[12].cast<MatrixXd>();
                std::vector<std::string> term_names = t[13].cast<std::vector<std::string>>();
                VectorXd term_coefficients = t[14].cast<VectorXd>();
                std::vector<Term> terms = t[15].cast<std::vector<Term>>();
                size_t interactions_eligible = t[16].cast<size_t>();
                double min_observations_in_split = t[17].cast<double>();
                size_t ineligible_boosting_steps_added = t[18].cast<size_t>();
                size_t max_eligible_terms = t[19].cast<size_t>();
                size_t number_of_base_terms = t[20].cast<size_t>();
                VectorXd feature_importance = t[21].cast<VectorXd>();
                double dispersion_parameter = t[22].cast<double>();
                double min_training_prediction_or_response = t[23].cast<double>();
                double max_training_prediction_or_response = t[24].cast<double>();
                std::string validation_tuning_metric = t[25].cast<std::string>();
                double quantile = t[26].cast<double>();
                size_t m_optimal = t[27].cast<size_t>();
                size_t boosting_steps_before_interactions_are_allowed = t[28].cast<size_t>();
                bool monotonic_constraints_ignore_interactions = t[29].cast<bool>();
                size_t group_mse_by_prediction_bins = t[30].cast<size_t>();
                size_t group_mse_cycle_min_obs_in_bin = t[31].cast<size_t>();
                double cv_error = t[32].cast<double>();
                VectorXd term_importance = t[33].cast<VectorXd>();
                VectorXi term_main_predictor_indexes = t[34].cast<VectorXi>();
                VectorXi term_interaction_levels = t[35].cast<VectorXi>();
                size_t early_stopping_rounds = t[36].cast<size_t>();
                size_t num_first_steps_with_linear_effects_only = t[37].cast<size_t>();
                double penalty_for_non_linearity = t[38].cast<double>();
                double penalty_for_interactions = t[39].cast<double>();
                size_t max_terms = t[40].cast<size_t>();
                VectorXd min_predictor_values_in_training = t[41].cast<VectorXd>();
                VectorXd max_predictor_values_in_training = t[42].cast<VectorXd>();
                std::vector<std::string> term_affiliations = t[43].cast<std::vector<std::string>>();
                size_t number_of_unique_term_affiliations = t[44].cast<size_t>();
                std::vector<std::string> unique_term_affiliations = t[45].cast<std::vector<std::string>>();
                std::map<std::string, size_t> unique_term_affiliation_map = t[46].cast<std::map<std::string, size_t>>();
                std::vector<std::vector<size_t>> base_predictors_in_each_unique_term_affiliation = t[47].cast<std::vector<std::vector<size_t>>>();
                double ridge_penalty = (t.size() > 48) ? t[48].cast<double>() : 0.0;
                bool mean_bias_correction = (t.size() > 49) ? t[49].cast<bool>() : false;
                bool faster_convergence = (t.size() > 50) ? t[50].cast<bool>() : false;
                std::vector<VectorXd> cv_validation_predictions_all_folds = (t.size() > 51) ? t[51].cast<std::vector<VectorXd>>() : std::vector<VectorXd>();
                std::vector<VectorXd> cv_y_all_folds = (t.size() > 52) ? t[52].cast<std::vector<VectorXd>>() : std::vector<VectorXd>();
                std::vector<VectorXd> cv_sample_weight_all_folds = (t.size() > 53) ? t[53].cast<std::vector<VectorXd>>() : std::vector<VectorXd>();
                std::vector<VectorXi> cv_validation_indexes_all_folds = (t.size() > 54) ? t[54].cast<std::vector<VectorXi>>() : std::vector<VectorXi>();
                Preprocessor preprocessor = (t.size() > 55) ? t[55].cast<Preprocessor>() : Preprocessor();
                bool preprocess = (t.size() > 56) ? t[56].cast<bool>() : false;
                double validation_ratio = (t.size() > 57) ? t[57].cast<double>() : std::numeric_limits<double>::quiet_NaN();
                double time_limit = (t.size() > 58) ? t[58].cast<double>() : std::numeric_limits<double>::quiet_NaN();
                APLRRegressor a(m, v, random_state, loss_function, link_function, n_jobs, cv_folds, bins, verbosity, max_interaction_level,
                                max_interactions, min_observations_in_split, ineligible_boosting_steps_added, max_eligible_terms, dispersion_parameter,
                                validation_tuning_metric, quantile);
                a.intercept = intercept;
                a.validation_error_steps = validation_error_steps;
                a.term_names = term_names;
                a.term_coefficients = term_coefficients;
                a.terms = terms;
                a.interactions_eligible = interactions_eligible;
                a.number_of_base_terms = number_of_base_terms;
                a.feature_importance = feature_importance;
                a.min_training_prediction_or_response = min_training_prediction_or_response;
                a.max_training_prediction_or_response = max_training_prediction_or_response;
                a.m_optimal = m_optimal;
                a.boosting_steps_before_interactions_are_allowed = boosting_steps_before_interactions_are_allowed;
                a.monotonic_constraints_ignore_interactions = monotonic_constraints_ignore_interactions;
                a.group_mse_by_prediction_bins = group_mse_by_prediction_bins;
                a.group_mse_cycle_min_obs_in_bin = group_mse_cycle_min_obs_in_bin;
                a.cv_error = cv_error;
                a.term_importance = term_importance;
                a.term_main_predictor_indexes = term_main_predictor_indexes;
                a.term_interaction_levels = term_interaction_levels;
                a.early_stopping_rounds = early_stopping_rounds;
                a.num_first_steps_with_linear_effects_only = num_first_steps_with_linear_effects_only;
                a.penalty_for_non_linearity = penalty_for_non_linearity;
                a.penalty_for_interactions = penalty_for_interactions;
                a.max_terms = max_terms;
                a.min_predictor_values_in_training = min_predictor_values_in_training;
                a.max_predictor_values_in_training = max_predictor_values_in_training;
                a.term_affiliations = term_affiliations;
                a.number_of_unique_term_affiliations = number_of_unique_term_affiliations;
                a.unique_term_affiliations = unique_term_affiliations;
                a.unique_term_affiliation_map = unique_term_affiliation_map;
                a.base_predictors_in_each_unique_term_affiliation = base_predictors_in_each_unique_term_affiliation;
                a.ridge_penalty = ridge_penalty;
                a.mean_bias_correction = mean_bias_correction;
                a.faster_convergence = faster_convergence;
                a.cv_validation_predictions_all_folds = cv_validation_predictions_all_folds;
                a.cv_y_all_folds = cv_y_all_folds;
                a.cv_sample_weight_all_folds = cv_sample_weight_all_folds;
                a.cv_validation_indexes_all_folds = cv_validation_indexes_all_folds;
                a.preprocessor = preprocessor;
                a.preprocess = preprocess;
                a.validation_ratio = validation_ratio;
                a.time_limit = time_limit;
                a.term_type = (t.size() > 59) ? t[59].cast<std::string>() : "aplr";
                a.interaction_knots = (t.size() > 60) ? t[60].cast<size_t>() : a.interaction_knots;
                a.spline_degrees_of_freedom = (t.size() > 61) ? t[61].cast<double>() : a.spline_degrees_of_freedom;
                a.interaction_degrees_of_freedom = (t.size() > 62) ? t[62].cast<double>() : a.interaction_degrees_of_freedom;
                const bool is_spline_model_from_an_earlier_version{t.size() == 63 && a.term_type == "spline" && !a.terms.empty()};
                if (is_spline_model_from_an_earlier_version)
                {
                    a.spline_degrees_of_freedom_used = a.spline_degrees_of_freedom;
                    a.interaction_degrees_of_freedom_used = a.interaction_degrees_of_freedom;
                }
                else if (t.size() > 65)
                {
                    a.interaction_degrees_of_freedom_multiplier = t[63].cast<double>();
                    a.spline_degrees_of_freedom_used = t[64].cast<double>();
                    a.interaction_degrees_of_freedom_used = t[65].cast<double>();
                }

                return a;
            }));

    py::class_<Term>(m, "Term", py::module_local())
        .def_readwrite("name", &Term::name)
        .def_readwrite("base_term", &Term::base_term)
        .def_readwrite("given_terms", &Term::given_terms)
        .def_readwrite("split_point", &Term::split_point)
        .def_readwrite("direction_right", &Term::direction_right)
        .def_readwrite("coefficient", &Term::coefficient)
        .def_readwrite("coefficient_steps", &Term::coefficient_steps)
        .def_readwrite("estimated_term_importance", &Term::estimated_term_importance)
        .def_readwrite("min_value_in_training", &Term::min_value_in_training)
        .def_readwrite("max_value_in_training", &Term::max_value_in_training)
        .def_readwrite("predictor_affiliation", &Term::predictor_affiliation)
        .def_property_readonly("is_spline", [](const Term &a)
                               { return static_cast<bool>(a.spline); })
        .def("get_spline_pieces", [](const Term &a)
             { return a.spline ? a.spline->calculate_pieces() : MatrixXd(0, 0); })
        .def(py::pickle(
            [](const Term &a) { // __getstate__
                /* Return a tuple that fully encodes the state of the object */
                py::tuple state = py::make_tuple(a.name, a.base_term, a.given_terms, a.split_point, a.direction_right, a.coefficient, a.coefficient_steps,
                                      a.split_point_search_errors_sum, a.estimated_term_importance, a.predictor_affiliation,
                                      a.min_value_in_training, a.max_value_in_training);
                if (!a.spline)
                    return state;
                const Spline &s{*a.spline};
                return py::tuple(state + py::make_tuple(py::make_tuple(s.knots, s.other_knots, s.min_value, s.max_value, s.other_min_value,
                                                                       s.other_max_value, s.values, s.d2, s.other_d2, s.d2_other_d2,
                                                                       s.scale.center, s.scale.scale, s.other_scale.center, s.other_scale.scale)));
            },
            [](py::tuple t) { // __setstate__
                const bool is_from_earlier_version{t.size() == 10}; // Did not have the lowest and highest value in training
                if (!is_from_earlier_version && t.size() != 12 && t.size() != 13)
                    throw std::runtime_error("Invalid state!");

                /* Create a new C++ instance */
                std::string name = t[0].cast<std::string>();
                size_t base_term = t[1].cast<size_t>();
                std::vector<Term> given_terms = t[2].cast<std::vector<Term>>();
                double split_point = t[3].cast<double>();
                bool direction_right = t[4].cast<bool>();
                double coefficient = t[5].cast<double>();
                VectorXd coefficient_steps = t[6].cast<VectorXd>();
                double split_point_search_errors_sum = t[7].cast<double>();
                double estimated_term_importance = t[8].cast<double>();
                std::string predictor_affiliation = t[9].cast<std::string>();

                Term a(base_term, given_terms, split_point, direction_right, coefficient);
                a.name = name;
                a.coefficient_steps = coefficient_steps;
                a.split_point_search_errors_sum = split_point_search_errors_sum;
                a.estimated_term_importance = estimated_term_importance;
                a.predictor_affiliation = predictor_affiliation;
                if (!is_from_earlier_version)
                {
                    a.min_value_in_training = t[10].cast<double>();
                    a.max_value_in_training = t[11].cast<double>();
                }
                const bool is_spline{t.size() == 13};
                if (is_spline)
                {
                    const py::tuple s = t[12].cast<py::tuple>();
                    a.spline = std::make_shared<Spline>();
                    a.spline->knots = s[0].cast<VectorXd>();
                    a.spline->other_knots = s[1].cast<VectorXd>();
                    a.spline->min_value = s[2].cast<double>();
                    a.spline->max_value = s[3].cast<double>();
                    a.spline->other_min_value = s[4].cast<double>();
                    a.spline->other_max_value = s[5].cast<double>();
                    a.spline->values = s[6].cast<MatrixXd>();
                    a.spline->d2 = s[7].cast<MatrixXd>();
                    a.spline->other_d2 = s[8].cast<MatrixXd>();
                    a.spline->d2_other_d2 = s[9].cast<MatrixXd>();
                    a.spline->scale.center = s[10].cast<double>();
                    a.spline->scale.scale = s[11].cast<double>();
                    a.spline->other_scale.center = s[12].cast<double>();
                    a.spline->other_scale.scale = s[13].cast<double>();
                }

                return a;
            }));

    py::class_<APLRClassifier>(m, "APLRClassifier", py::module_local())
        .def(py::init<int &, double &, int &, int &, int &, int &, int &, int &, int &, double &, int &, int &, int &, bool &, int &, int &,
                      double &, double &, int &, double &, bool &, double &, double &>(),
             py::arg("m") = 10000, py::arg("v") = 0.5, py::arg("random_state") = 0, py::arg("n_jobs") = 0, py::arg("cv_folds") = 5,
             py::arg("bins") = 300, py::arg("verbosity") = 0,
             py::arg("max_interaction_level") = 1, py::arg("max_interactions") = 100000, py::arg("min_observations_in_split") = 0.3,
             py::arg("ineligible_boosting_steps_added") = 15, py::arg("max_eligible_terms") = 7,
             py::arg("boosting_steps_before_interactions_are_allowed") = 0, py::arg("monotonic_constraints_ignore_interactions") = false,
             py::arg("early_stopping_rounds") = 200, py::arg("num_first_steps_with_linear_effects_only") = 0,
             py::arg("penalty_for_non_linearity") = 0.0, py::arg("penalty_for_interactions") = 0.5, py::arg("max_terms") = 0,
             py::arg("ridge_penalty") = 0.0001, py::arg("preprocess") = true, py::arg("validation_ratio") = std::numeric_limits<double>::quiet_NaN(),
             py::arg("time_limit") = std::numeric_limits<double>::quiet_NaN())
        .def("fit", py::overload_cast<const Eigen::MatrixXd &, const std::vector<std::string> &, const Eigen::VectorXd &, const std::vector<std::string> &, const Eigen::MatrixXi &, const std::vector<size_t> &, const std::vector<int> &, const std::vector<std::vector<size_t>> &, const std::vector<double> &, const std::vector<double> &, const std::vector<double> &, const std::vector<double> &, const std::vector<std::vector<size_t>> &>(&APLRClassifier::fit), py::arg("X"), py::arg("y"), py::arg("sample_weight") = VectorXd(0), py::arg("X_names") = std::vector<std::string>(),
             py::arg("cv_observations") = MatrixXd(0, 0), py::arg("prioritized_predictors_indexes") = std::vector<size_t>(),
             py::arg("monotonic_constraints") = std::vector<int>(), py::arg("interaction_constraints") = std::vector<std::vector<size_t>>(),
             py::arg("predictor_learning_rates") = std::vector<double>(),
             py::arg("predictor_penalties_for_non_linearity") = std::vector<double>(),
             py::arg("predictor_penalties_for_interactions") = std::vector<double>(),
             py::arg("predictor_min_observations_in_split") = std::vector<double>(),
             py::arg("interactions_without_main_effects") = std::vector<std::vector<size_t>>())
        .def("fit", py::overload_cast<const CppDataFrame &, const std::vector<std::string> &, const VectorXd &, const std::vector<std::string> &, const MatrixXi &, const std::vector<size_t> &, const std::vector<int> &, const std::vector<std::vector<size_t>> &, const std::vector<double> &, const std::vector<double> &, const std::vector<double> &, const std::vector<double> &, const std::vector<std::vector<size_t>> &>(&APLRClassifier::fit), py::arg("X_df"), py::arg("y"), py::arg("sample_weight") = VectorXd(0), py::arg("X_names") = std::vector<std::string>(),
             py::arg("cv_observations") = MatrixXd(0, 0), py::arg("prioritized_predictors_indexes") = std::vector<size_t>(),
             py::arg("monotonic_constraints") = std::vector<int>(), py::arg("interaction_constraints") = std::vector<std::vector<size_t>>(),
             py::arg("predictor_learning_rates") = std::vector<double>(),
             py::arg("predictor_penalties_for_non_linearity") = std::vector<double>(),
             py::arg("predictor_penalties_for_interactions") = std::vector<double>(),
             py::arg("predictor_min_observations_in_split") = std::vector<double>(),
             py::arg("interactions_without_main_effects") = std::vector<std::vector<size_t>>())
        .def("predict_class_probabilities", py::overload_cast<const Eigen::MatrixXd &, bool>(&APLRClassifier::predict_class_probabilities), py::arg("X"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("predict", py::overload_cast<const Eigen::MatrixXd &, bool>(&APLRClassifier::predict), py::arg("X"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_local_feature_contribution", py::overload_cast<const Eigen::MatrixXd &, bool>(&APLRClassifier::calculate_local_feature_contribution), py::arg("X"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("get_categories", &APLRClassifier::get_categories)
        .def("get_logit_model", &APLRClassifier::get_logit_model, py::arg("category"))
        .def("get_validation_error_steps", &APLRClassifier::get_validation_error_steps)
        .def("get_cv_error", &APLRClassifier::get_cv_error)
        .def("get_feature_importance", &APLRClassifier::get_feature_importance)
        .def("get_unique_term_affiliations", &APLRClassifier::get_unique_term_affiliations)
        .def("get_base_predictors_in_each_unique_term_affiliation", &APLRClassifier::get_base_predictors_in_each_unique_term_affiliation)
        .def("predict_class_probabilities", py::overload_cast<const CppDataFrame &, bool>(&APLRClassifier::predict_class_probabilities), py::arg("X_df"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("predict", py::overload_cast<const CppDataFrame &, bool>(&APLRClassifier::predict), py::arg("X_df"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("calculate_local_feature_contribution", py::overload_cast<const CppDataFrame &, bool>(&APLRClassifier::calculate_local_feature_contribution), py::arg("X_df"), py::arg("cap_predictions_to_minmax_in_training") = true)
        .def("set_progress_callback", &APLRClassifier::set_progress_callback, py::arg("callback"))
        .def("clear_progress_callback", &APLRClassifier::clear_progress_callback)
        .def("clear_cv_results", &APLRClassifier::clear_cv_results)
        .def_readwrite("m", &APLRClassifier::m)
        .def_readwrite("v", &APLRClassifier::v)
        .def_readwrite("cv_folds", &APLRClassifier::cv_folds)
        .def_readwrite("n_jobs", &APLRClassifier::n_jobs)
        .def_readwrite("random_state", &APLRClassifier::random_state)
        .def_readwrite("bins", &APLRClassifier::bins)
        .def_readwrite("verbosity", &APLRClassifier::verbosity)
        .def_readwrite("max_interaction_level", &APLRClassifier::max_interaction_level)
        .def_readwrite("max_interactions", &APLRClassifier::max_interactions)
        .def_readwrite("min_observations_in_split", &APLRClassifier::min_observations_in_split)
        .def_readwrite("ineligible_boosting_steps_added", &APLRClassifier::ineligible_boosting_steps_added)
        .def_readwrite("max_eligible_terms", &APLRClassifier::max_eligible_terms)
        .def_readwrite("validation_error_steps", &APLRClassifier::validation_error_steps)
        .def_readwrite("cv_error", &APLRClassifier::cv_error)
        .def_readwrite("feature_importance", &APLRClassifier::feature_importance)
        .def_readwrite("categories", &APLRClassifier::categories)
        .def_readwrite("logit_models", &APLRClassifier::logit_models)
        .def_readwrite("boosting_steps_before_interactions_are_allowed", &APLRClassifier::boosting_steps_before_interactions_are_allowed)
        .def_readwrite("monotonic_constraints_ignore_interactions", &APLRClassifier::monotonic_constraints_ignore_interactions)
        .def_readwrite("early_stopping_rounds", &APLRClassifier::early_stopping_rounds)
        .def_readwrite("num_first_steps_with_linear_effects_only", &APLRClassifier::num_first_steps_with_linear_effects_only)
        .def_readwrite("penalty_for_non_linearity", &APLRClassifier::penalty_for_non_linearity)
        .def_readwrite("penalty_for_interactions", &APLRClassifier::penalty_for_interactions)
        .def_readwrite("max_terms", &APLRClassifier::max_terms)
        .def_readwrite("unique_term_affiliations", &APLRClassifier::unique_term_affiliations)
        .def_readwrite("unique_term_affiliation_map", &APLRClassifier::unique_term_affiliation_map)
        .def_readwrite("base_predictors_in_each_unique_term_affiliation", &APLRClassifier::base_predictors_in_each_unique_term_affiliation)
        .def_readwrite("ridge_penalty", &APLRClassifier::ridge_penalty)
        .def_readwrite("preprocessor", &APLRClassifier::preprocessor)
        .def_readwrite("preprocess", &APLRClassifier::preprocess)
        .def_readwrite("validation_ratio", &APLRClassifier::validation_ratio)
        .def_readwrite("time_limit", &APLRClassifier::time_limit)
        .def_readwrite("term_type", &APLRClassifier::term_type)
        .def_readwrite("interaction_knots", &APLRClassifier::interaction_knots)
        .def_readwrite("spline_degrees_of_freedom", &APLRClassifier::spline_degrees_of_freedom)
        .def_readwrite("interaction_degrees_of_freedom", &APLRClassifier::interaction_degrees_of_freedom)
        .def_readwrite("interaction_degrees_of_freedom_multiplier", &APLRClassifier::interaction_degrees_of_freedom_multiplier)
        .def(py::pickle(
            [](const APLRClassifier &a) { // __getstate__
                /* Return a tuple that fully encodes the state of the object */
                return py::make_tuple(a.m, a.v, a.random_state, a.n_jobs, a.cv_folds, a.bins, a.verbosity,
                                      a.max_interaction_level, a.max_interactions, a.min_observations_in_split, a.ineligible_boosting_steps_added,
                                      a.max_eligible_terms, a.logit_models, a.categories, a.validation_error_steps, a.cv_error,
                                      a.feature_importance, a.boosting_steps_before_interactions_are_allowed,
                                      a.monotonic_constraints_ignore_interactions, a.early_stopping_rounds,
                                      a.num_first_steps_with_linear_effects_only, a.penalty_for_non_linearity, a.penalty_for_interactions,
                                      a.max_terms, a.unique_term_affiliations, a.unique_term_affiliation_map, a.base_predictors_in_each_unique_term_affiliation,
                                      a.ridge_penalty, a.preprocessor, a.preprocess, a.validation_ratio, a.time_limit, a.term_type, a.interaction_knots, a.spline_degrees_of_freedom, a.interaction_degrees_of_freedom,
                                      a.interaction_degrees_of_freedom_multiplier);
            },
            [](py::tuple t) { // __setstate__
                if (t.size() < 27)
                    throw std::runtime_error("The pickled APLRClassifier is too old. The oldest compatible version is 10.6.1.");

                /* Create a new C++ instance */
                size_t m = t[0].cast<size_t>();
                double v = t[1].cast<double>();
                size_t random_state = t[2].cast<size_t>();
                size_t n_jobs = t[3].cast<size_t>();
                size_t cv_folds = t[4].cast<size_t>();
                size_t bins = t[5].cast<size_t>();
                size_t verbosity = t[6].cast<size_t>();
                size_t max_interaction_level = t[7].cast<size_t>();
                size_t max_interactions = t[8].cast<size_t>();
                double min_observations_in_split = t[9].cast<double>();
                size_t ineligible_boosting_steps_added = t[10].cast<size_t>();
                size_t max_eligible_terms = t[11].cast<size_t>();
                std::map<std::string, APLRRegressor> logit_models = t[12].cast<std::map<std::string, APLRRegressor>>();
                std::vector<std::string> categories = t[13].cast<std::vector<std::string>>();
                MatrixXd validation_error_steps = t[14].cast<MatrixXd>();
                double cv_error = t[15].cast<double>();
                VectorXd feature_importance = t[16].cast<VectorXd>();
                size_t boosting_steps_before_interactions_are_allowed = t[17].cast<size_t>();
                bool monotonic_constraints_ignore_interactions = t[18].cast<bool>();
                size_t early_stopping_rounds = t[19].cast<size_t>();
                size_t num_first_steps_with_linear_effects_only = t[20].cast<size_t>();
                double penalty_for_non_linearity = t[21].cast<double>();
                double penalty_for_interactions = t[22].cast<double>();
                size_t max_terms = t[23].cast<size_t>();
                std::vector<std::string> unique_term_affiliations = t[24].cast<std::vector<std::string>>();
                std::map<std::string, size_t> unique_term_affiliation_map = t[25].cast<std::map<std::string, size_t>>();
                std::vector<std::vector<size_t>> base_predictors_in_each_unique_term_affiliation = t[26].cast<std::vector<std::vector<size_t>>>();
                double ridge_penalty = (t.size() > 27) ? t[27].cast<double>() : 0.0;
                Preprocessor preprocessor = (t.size() > 28) ? t[28].cast<Preprocessor>() : Preprocessor();
                bool preprocess = (t.size() > 29) ? t[29].cast<bool>() : false;
                double validation_ratio = (t.size() > 30) ? t[30].cast<double>() : std::numeric_limits<double>::quiet_NaN();
                double time_limit = (t.size() > 31) ? t[31].cast<double>() : std::numeric_limits<double>::quiet_NaN();
                APLRClassifier a(m, v, random_state, n_jobs, cv_folds, bins, verbosity, max_interaction_level, max_interactions,
                                 min_observations_in_split, ineligible_boosting_steps_added, max_eligible_terms);
                a.logit_models = logit_models;
                a.categories = categories;
                a.validation_error_steps = validation_error_steps;
                a.cv_error = cv_error;
                a.feature_importance = feature_importance;
                a.boosting_steps_before_interactions_are_allowed = boosting_steps_before_interactions_are_allowed;
                a.monotonic_constraints_ignore_interactions = monotonic_constraints_ignore_interactions;
                a.early_stopping_rounds = early_stopping_rounds;
                a.num_first_steps_with_linear_effects_only = num_first_steps_with_linear_effects_only;
                a.penalty_for_non_linearity = penalty_for_non_linearity;
                a.penalty_for_interactions = penalty_for_interactions;
                a.max_terms = max_terms;
                a.unique_term_affiliations = unique_term_affiliations;
                a.unique_term_affiliation_map = unique_term_affiliation_map;
                a.base_predictors_in_each_unique_term_affiliation = base_predictors_in_each_unique_term_affiliation;
                a.ridge_penalty = ridge_penalty;
                a.preprocessor = preprocessor;
                a.preprocess = preprocess;
                a.validation_ratio = validation_ratio;
                a.time_limit = time_limit;
                a.term_type = (t.size() > 32) ? t[32].cast<std::string>() : "aplr";
                a.interaction_knots = (t.size() > 33) ? t[33].cast<size_t>() : a.interaction_knots;
                a.spline_degrees_of_freedom = (t.size() > 34) ? t[34].cast<double>() : a.spline_degrees_of_freedom;
                a.interaction_degrees_of_freedom = (t.size() > 35) ? t[35].cast<double>() : a.interaction_degrees_of_freedom;
                a.interaction_degrees_of_freedom_multiplier = (t.size() > 36) ? t[36].cast<double>() : a.interaction_degrees_of_freedom_multiplier;

                return a;
            }));
}

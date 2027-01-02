#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../dependencies/eigen-3.4.0/Eigen/Dense"
#include "APLRClassifier.h"
#include "APLRRegressor.h"
#include "CppDataFrame.h"
#include "Preprocessor.h"
#include "Spline.h"
#include "ThreadPool.h"
#include "functions.h"
#include "term.h"

using namespace Eigen;

double calculate_custom_loss(const VectorXd &y, const VectorXd &predictions, const VectorXd &, const VectorXi &, const MatrixXd &)
{
    return (y - predictions).array().square().mean();
}

VectorXd calculate_custom_negative_gradient(const VectorXd &y, const VectorXd &predictions, const VectorXi &, const MatrixXd &)
{
    return y - predictions;
}

VectorXd calculate_custom_hessian(const VectorXd &y, const VectorXd &, const VectorXi &, const MatrixXd &)
{
    return VectorXd::Ones(y.size());
}

bool approximately_equal_matrix(const MatrixXd &left, const MatrixXd &right, double tolerance = 1e-9)
{
    return left.rows() == right.rows() && left.cols() == right.cols() &&
           ((left - right).array().abs() <= tolerance).all();
}

struct RegressionFixture
{
    MatrixXd train;
    MatrixXd test;
    VectorXd response;
    VectorXd test_response;
    VectorXd weights;
};

RegressionFixture make_regression_fixture()
{
    RegressionFixture fixture{MatrixXd(24, 3), MatrixXd(8, 3), VectorXd(24), VectorXd(8), VectorXd::Ones(24)};
    for (Index row = 0; row < fixture.train.rows(); ++row)
    {
        fixture.train(row, 0) = -2.0 + row / 5.0;
        fixture.train(row, 1) = (row % 4) - 1.5;
        fixture.train(row, 2) = (row % 3 == 0) ? 0.0 : 1.0;
        fixture.response(row) = 1.5 + 2.0 * fixture.train(row, 0) - fixture.train(row, 1) + fixture.train(row, 2);
        fixture.weights(row) = 1.0 + (row % 3) * 0.25;
    }
    for (Index row = 0; row < fixture.test.rows(); ++row)
    {
        fixture.test(row, 0) = -1.8 + row / 4.0;
        fixture.test(row, 1) = (row % 4) - 1.5;
        fixture.test(row, 2) = row % 2;
        fixture.test_response(row) = 1.5 + 2.0 * fixture.test(row, 0) - fixture.test(row, 1) + fixture.test(row, 2);
    }
    return fixture;
}

CppDataFrame make_numeric_frame(const MatrixXd &matrix)
{
    return CppDataFrame::from_matrix(matrix, {"signal", "level", "flag"});
}

class Tests
{
    size_t passed = 0;
    size_t failed = 0;

    void check(const std::string &name, bool condition)
    {
        if (condition)
            ++passed;
        else
        {
            ++failed;
            std::cerr << "FAIL: " << name << "\n";
        }
    }

    template <typename Callable>
    void test(const std::string &name, Callable callable)
    {
        try
        {
            callable();
            check(name, true);
        }
        catch (const std::exception &error)
        {
            std::cerr << "FAIL: " << name << " threw: " << error.what() << "\n";
            check(name, false);
        }
    }

    APLRRegressor configured_regressor(const std::string &loss = "mse")
    {
        APLRRegressor model(12, 0.2, 7, loss, "identity", 1, 3, 6, 0, 1, 10, 2, 2, 3);
        model.max_interaction_level = 1;
        model.max_terms = 6;
        model.early_stopping_rounds = 4;
        model.penalty_for_interactions = 0.0;
        model.ridge_penalty = 0.01;
        return model;
    }

    void dataframe_and_preprocessor()
    {
        CppDataFrame frame;
        frame.add_column("number", std::vector<double>{1.0, NAN_DOUBLE, 3.0});
        frame.add_column("category", std::vector<std::string>{"a", "b", "a"});
        check("dataframe row count", frame.get_num_rows() == 3);
        check("dataframe preserves columns", frame.get_column_names_in_order() == std::vector<std::string>{"number", "category"});

        Preprocessor preprocessor;
        VectorXd weights = VectorXd::Ones(3);
        auto transformed = preprocessor.fit_transform(frame, weights);
        check("preprocessor fits", preprocessor.is_fitted());
        check("preprocessor expands missing and category columns", transformed.first.rows() == 3 && transformed.first.cols() == 4);
        check("preprocessor transform has stable shape", preprocessor.transform(frame).first.cols() == transformed.first.cols());
        MatrixXd numeric(3, 2);
        numeric << 1.0, 4.0, 2.0, 5.0, 3.0, 6.0;
        Preprocessor matrix_preprocessor;
        auto matrix_transformed = matrix_preprocessor.fit_transform(numeric, weights, {"left", "right"});
        check("matrix preprocessor fits", matrix_preprocessor.is_fitted());
        check("matrix preprocessor preserves numeric shape", matrix_transformed.first.rows() == 3 && matrix_transformed.first.cols() == 2);
        check("matrix preprocessor preserves names", matrix_transformed.second == std::vector<std::string>{"left", "right"});

        bool threw = false;
        try
        {
            frame.add_column("wrong", std::vector<double>{1.0});
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("dataframe rejects unequal columns", threw);
    }

    void imputer_encoder_and_utilities()
    {
        MedianImputer<double> imputer;
        imputer.fit({1.0, NAN_DOUBLE, 5.0}, {1.0, 1.0, 1.0});
        auto result = imputer.transform({1.0, NAN_DOUBLE, 5.0});
        check("median imputer uses observed median", is_approximately_equal(imputer.get_median(), 3.0));
        check("median imputer creates missing indicator", result.second == std::vector<double>{0.0, 1.0, 0.0});

        OneHotEncoder encoder;
        encoder.fit({"red", "blue", "red"});
        std::vector<std::vector<int>> encoded = encoder.transform({"blue", "green"});
        check("one hot encoder learns categories", encoder.get_categories().size() == 2);
        check("one hot encoder preserves row count", encoded.size() == 2 && encoded.front().size() == 2);

        VectorXd values(3);
        values << 1.0, 2.0, 3.0;
        check("mse utility", is_approximately_equal(calculate_mean_error(calculate_errors(values, values + VectorXd::Ones(3), VectorXd::Ones(3)), VectorXd::Ones(3)), 1.0));
        VectorXi integers(3);
        integers << 1, 1, 2;
        check("unique integer utility", get_unique_integers(integers).size() == 2);
    }

    void dataframe_edge_cases()
    {
        CppDataFrame frame;
        frame.add_column("z", std::vector<double>{3.0, 4.0});
        frame.add_column("a", std::vector<double>{1.0, 2.0});
        check("dataframe numeric type detection", frame.is_numeric_column("z") && !frame.empty());
        check("dataframe map names are complete", get_unique_strings(frame.get_column_names()).size() == 2);
        check("dataframe numeric access", frame.get_numeric_column("a")[1] == 2.0);
        auto matrix_result = frame.to_matrix();
        check("dataframe matrix conversion shape", matrix_result.first.rows() == 2 && matrix_result.first.cols() == 2);
        check("dataframe matrix conversion names", matrix_result.second == std::vector<std::string>{"z", "a"});

        CppDataFrame copied(frame);
        copied.add_column("a", std::vector<double>{8.0, 9.0});
        check("dataframe copy is deep", frame.get_numeric_column("a")[0] == 1.0 && copied.get_numeric_column("a")[0] == 8.0);
        CppDataFrame assigned;
        assigned = frame;
        check("dataframe assignment copies values", assigned.get_numeric_column("z")[0] == 3.0);

        CppDataFrame mixed = frame;
        mixed.add_column("kind", std::vector<std::string>{"x", "y"});
        bool wrong_type = false;
        try
        {
            mixed.to_matrix();
        }
        catch (const std::runtime_error &)
        {
            wrong_type = true;
        }
        check("dataframe rejects categorical matrix conversion", wrong_type);
        bool missing_column = false;
        try
        {
            frame.get_string_column("a");
        }
        catch (const std::runtime_error &)
        {
            missing_column = true;
        }
        check("dataframe rejects wrong column type", missing_column);
    }

    void utility_functions()
    {
        VectorXd y(3), predicted(3), weights(3);
        y << 1.0, 2.0, 4.0;
        predicted << 2.0, 1.0, 2.0;
        weights << 1.0, 2.0, 1.0;
        VectorXi groups(3);
        groups << 0, 0, 1;
        std::set<int> unique_groups{0, 1};
        check("all_are_equal", all_are_equal(y, y));
        check("loss helpers return aligned vectors", calculate_mse_errors(y, predicted).size() == 3 && calculate_absolute_errors(y, predicted).size() == 3 && calculate_huber_errors(y, predicted, 1.0).size() == 3);
        check("probability and positive loss helpers", calculate_binomial_errors(VectorXd::Constant(3, 1.0), VectorXd::Constant(3, 0.5)).size() == 3 && calculate_poisson_errors(y, predicted).size() == 3 && calculate_gamma_errors(y, predicted).size() == 3);
        check("specialized loss helpers", calculate_tweedie_errors(y, predicted).size() == 3 && calculate_negative_binomial_errors(y, predicted, 1.0).size() == 3 && calculate_cauchy_errors(y, predicted, 1.0).size() == 3 && calculate_weibull_errors(y, predicted, 1.0).size() == 3 && calculate_exponential_power_errors(y, predicted, 2.0).size() == 3);
        check("quantile and group loss helpers", calculate_quantile_errors(y, predicted, 0.5).size() == 3 && calculate_group_mse_errors(y, predicted, groups, unique_groups, weights).size() == 3);
        check("weighted average", is_approximately_equal(calculate_weighted_average(y, weights), 2.25));
        check("sum and one-observation errors", is_approximately_equal(calculate_sum_error(VectorXd::Ones(3)), 3.0) && is_approximately_equal(calculate_mse_error_one_observation(2.0, 1.0), 1.0) && is_approximately_equal(calculate_error_one_observation(2.0, 1.0, 2.0), 2.0));
        check("indicator helpers", calculate_indicator(y).size() == 3 && calculate_indicator(groups).size() == 3);
        check("standard deviation and quantile", std::isfinite(calculate_standard_deviation(y)) && std::isfinite(calculate_quantile(y, 0.5)));
        check("duplicate removal", remove_duplicate_elements_from_vector(std::vector<size_t>{2, 1, 2}).size() == 2 && remove_duplicate_elements_from_vector(std::vector<double>{2.0, 1.0, 2.0}).size() == 2);
        check("combination generation", generate_combinations_and_one_additional_column({{1.0, 2.0}, {3.0, 4.0}}).rows() == 4);
        VectorXd linear(3);
        linear << -100.0, 0.0, 100.0;
        VectorXd logit = transform_linear_predictor_to_predictions(linear, "logit");
        check("link transforms are bounded", logit[0] > 0.0 && logit[2] < 1.0 && transform_linear_predictor_to_predictions(linear, "log")[1] == 1.0);
        bool invalid_quantile = false;
        try
        {
            calculate_quantile(y, 1.1);
        }
        catch (const std::runtime_error &)
        {
            invalid_quantile = true;
        }
        check("quantile validates its range", invalid_quantile);
        bool invalid_matrix = false;
        try
        {
            VectorXd bad = y;
            bad[1] = NAN_DOUBLE;
            throw_error_if_matrix_has_nan_or_infinite_elements(bad, "bad");
        }
        catch (const std::runtime_error &)
        {
            invalid_matrix = true;
        }
        check("matrix validation rejects NaN", invalid_matrix);
    }

    void thread_pool_and_term_details()
    {
        ThreadPool pool(2);
        auto first = pool.enqueue([](int value)
                                  { return value * 2; }, 21);
        auto second = pool.enqueue([]
                                   { return 7; });
        check("thread pool returns task results", first.get() == 42 && second.get() == 7);

        Term term(0);
        term.split_point = 0.5;
        term.coefficient = 2.0;
        term.set_monotonic_constraint(1);
        check("term monotonic constraint accessors", term.get_monotonic_constraint() == 1);
        MatrixXd input(3, 1);
        input << 0.0, 0.5, 1.0;
        check("term univariate evaluation", term.calculate_without_interactions(input.col(0)).size() == 3 && term.calculate_contribution_to_linear_predictor(input).size() == 3);
        term.ineligible_boosting_steps = 4;
        term.estimated_term_importance = 2.0;
        check("term state accessors", !term.get_can_be_used_as_a_given_term() && is_approximately_equal(term.get_estimated_term_importance(), 2.0));
        Term copy = term;
        check("term copy resets ineligibility", copy.ineligible_boosting_steps == 0 && Term::equals_given_terms(term, copy));
        Term term_to_move{term};
        term_to_move.ineligible_boosting_steps = 4;
        const Term moved{std::move(term_to_move)};
        check("moving a term keeps ineligibility", moved.ineligible_boosting_steps == 4 && Term::equals_given_terms(term, moved));
        VectorXd gradient(3), sample_weight = VectorXd::Ones(3);
        gradient << 0.0, 1.0, 2.0;
        term.estimate_split_point(input, gradient, sample_weight, 3, 0.5, 1, false, 0.0, 0.0, 0.0, 1.0);
        check("term split estimation produces finite coefficient", std::isfinite(term.coefficient));
    }

    void regressor_fit_and_outputs()
    {
        auto fixture = make_regression_fixture();
        APLRRegressor model = configured_regressor();
        model.fit(fixture.train, fixture.response, fixture.weights, {"signal", "level", "flag"});
        VectorXd predictions = model.predict(fixture.test);
        check("regressor prediction shape", predictions.size() == fixture.test.rows());
        check("regressor predictions are finite", !matrix_has_nan_or_infinite_elements(predictions));
        check("regressor has fitted terms", model.terms.size() > 0);
        check("regressor reports finite cv error", std::isfinite(model.get_cv_error()));
        VectorXd feature_importance = model.calculate_feature_importance(fixture.test);
        VectorXd term_importance = model.calculate_term_importance(fixture.test);
        MatrixXd local_features = model.calculate_local_feature_contribution(fixture.test);
        MatrixXd local_terms = model.calculate_local_term_contribution(fixture.test);
        MatrixXd terms = model.calculate_terms(fixture.test);
        check("regressor feature importance shape", feature_importance.size() == static_cast<Index>(model.get_unique_term_affiliations().size()));
        check("regressor term importance shape", term_importance.size() == static_cast<Index>(model.terms.size()));
        check("regressor local contribution shapes", local_features.rows() == fixture.test.rows() && local_features.cols() == static_cast<Index>(model.get_unique_term_affiliations().size()));
        check("regressor local term contribution shape", local_terms.rows() == fixture.test.rows() && local_terms.cols() == static_cast<Index>(model.terms.size()));
        check("regressor term output shape", terms.rows() == fixture.test.rows() && terms.cols() == static_cast<Index>(model.terms.size()));
        check("regressor metadata lengths agree", model.get_term_names().size() == model.terms.size() + 1 && model.get_term_coefficients().size() == static_cast<Index>(model.terms.size() + 1) && model.get_term_affiliations().size() == model.terms.size());
        check("regressor reports optimal m", model.get_optimal_m() <= model.m);
        check("regressor reports validation metric", model.get_validation_tuning_metric() == "default");
        check("regressor feature getter shape", model.get_feature_importance().size() == static_cast<Index>(model.get_unique_term_affiliations().size()));
        check("regressor term getter shape", model.get_term_importance().size() == static_cast<Index>(model.terms.size()));
        check("regressor predictor metadata shape", model.get_term_main_predictor_indexes().size() == static_cast<Index>(model.terms.size()) && model.get_term_interaction_levels().size() == static_cast<Index>(model.terms.size()));
        check("regressor unique affiliations are available", model.get_unique_term_affiliations().size() == model.get_base_predictors_in_each_unique_term_affiliation().size());
        check("regressor selected contribution shape", model.calculate_local_contribution_from_selected_terms(fixture.test, {0, 1}).size() == fixture.test.rows());
        check("regressor matrix shape API", model.get_main_effect_shape(0).size() > 0);
    }

    void regressor_losses_and_callbacks()
    {
        auto fixture = make_regression_fixture();
        for (const std::string loss : {"mse", "mae", "huber", "cauchy"})
        {
            APLRRegressor model = configured_regressor(loss);
            model.fit(fixture.train, fixture.response, fixture.weights);
            check("regressor loss " + loss + " predicts", model.predict(fixture.test).size() == fixture.test.rows());
        }

        APLRRegressor custom = configured_regressor();
        bool callback_called = false;
        custom.calculate_custom_loss_function = calculate_custom_loss;
        custom.calculate_custom_negative_gradient_function = calculate_custom_negative_gradient;
        custom.calculate_custom_hessian_function = calculate_custom_hessian;
        custom.set_progress_callback([&callback_called](const std::string &)
                                     { callback_called = true; });
        custom.fit(fixture.train, fixture.response, fixture.weights);
        check("custom loss function is installed", static_cast<bool>(custom.calculate_custom_loss_function));
        check("custom gradient function is installed", static_cast<bool>(custom.calculate_custom_negative_gradient_function));
        check("custom hessian function is installed", static_cast<bool>(custom.calculate_custom_hessian_function));
        custom.remove_provided_custom_functions();
        check("custom functions can be removed", !custom.calculate_custom_loss_function && !custom.calculate_custom_negative_gradient_function && !custom.calculate_custom_hessian_function);
        custom.clear_progress_callback();
    }

    void remaining_model_modes_and_copying()
    {
        auto fixture = make_regression_fixture();
        VectorXd positive_response = fixture.response.array() - fixture.response.minCoeff() + 1.0;
        const std::vector<std::string> positive_losses = {"poisson", "gamma", "tweedie", "negative_binomial", "weibull", "exponential_power", "quantile"};
        for (const std::string loss : positive_losses)
        {
            APLRRegressor model = configured_regressor(loss);
            model.quantile = 0.75;
            model.dispersion_parameter = 1.5;
            model.fit(fixture.train, positive_response, fixture.weights);
            check("remaining regressor loss " + loss + " predicts", model.predict(fixture.test).size() == fixture.test.rows());
        }

        APLRRegressor log_model = configured_regressor();
        log_model.link_function = "log";
        log_model.fit(fixture.train, positive_response, fixture.weights);
        check("log link produces positive predictions", (log_model.predict(fixture.test).array() > 0.0).all());

        APLRRegressor custom = configured_regressor();
        custom.calculate_custom_transform_linear_predictor_to_predictions_function = [](const VectorXd &values)
        { return values.array().exp().matrix(); };
        custom.calculate_custom_differentiate_predictions_wrt_linear_predictor_function = [](const VectorXd &values)
        { return values.array().exp().matrix(); };
        custom.calculate_custom_differentiate2_predictions_wrt_linear_predictor_function = [](const VectorXd &values)
        { return values.array().exp().matrix(); };
        check("custom link functions are installed", static_cast<bool>(custom.calculate_custom_transform_linear_predictor_to_predictions_function) && static_cast<bool>(custom.calculate_custom_differentiate_predictions_wrt_linear_predictor_function) && static_cast<bool>(custom.calculate_custom_differentiate2_predictions_wrt_linear_predictor_function));

        APLRRegressor original = configured_regressor();
        original.fit(fixture.train, fixture.response, fixture.weights);
        APLRRegressor copied(original);
        APLRRegressor assigned;
        assigned = original;
        check("regressor copy preserves predictions", approximately_equal_matrix(original.predict(fixture.test), copied.predict(fixture.test), 1e-7));
        check("regressor assignment preserves predictions", approximately_equal_matrix(original.predict(fixture.test), assigned.predict(fixture.test), 1e-7));
    }

    void dataframe_overloads_and_preprocessing()
    {
        auto fixture = make_regression_fixture();
        CppDataFrame train = make_numeric_frame(fixture.train);
        CppDataFrame test_frame = make_numeric_frame(fixture.test);
        APLRRegressor matrix_model = configured_regressor();
        APLRRegressor frame_model = configured_regressor();
        matrix_model.fit(fixture.train, fixture.response, fixture.weights, {"signal", "level", "flag"});
        frame_model.fit(train, fixture.response, fixture.weights);
        check("dataframe regressor predictions match matrix", approximately_equal_matrix(matrix_model.predict(fixture.test), frame_model.predict(test_frame), 1e-7));
        check("dataframe feature importance matches matrix", approximately_equal_matrix(matrix_model.calculate_feature_importance(fixture.test), frame_model.calculate_feature_importance(test_frame), 1e-7));
        check("dataframe term importance matches matrix", approximately_equal_matrix(matrix_model.calculate_term_importance(fixture.test), frame_model.calculate_term_importance(test_frame), 1e-7));
        check("dataframe local terms match matrix", approximately_equal_matrix(matrix_model.calculate_local_term_contribution(fixture.test), frame_model.calculate_local_term_contribution(test_frame), 1e-7));
        check("dataframe terms match matrix", approximately_equal_matrix(matrix_model.calculate_terms(fixture.test), frame_model.calculate_terms(test_frame), 1e-7));
        check("dataframe selected contribution matches matrix", approximately_equal_matrix(matrix_model.calculate_local_contribution_from_selected_terms(fixture.test, {0, 1}), frame_model.calculate_local_contribution_from_selected_terms(test_frame, {0, 1}), 1e-7));

        APLRRegressor preprocessed = configured_regressor();
        preprocessed.preprocess = true;
        preprocessed.fit(train, fixture.response, fixture.weights);
        check("preprocessed dataframe prediction shape", preprocessed.predict(test_frame).size() == fixture.test.rows());
        check("preprocessor is fitted through model", preprocessed.preprocessor.is_fitted());
    }

    void classifier_outputs()
    {
        auto fixture = make_regression_fixture();
        std::vector<std::string> labels;
        for (Index row = 0; row < fixture.response.size(); ++row)
            labels.push_back(fixture.response(row) > fixture.response.mean() ? "high" : "low");

        APLRClassifier classifier(12, 0.2, 7, 1, 3, 6, 0, 1, 10, 2, 2, 3);
        classifier.preprocess = false;
        classifier.max_terms = 6;
        classifier.early_stopping_rounds = 4;
        classifier.fit(fixture.train, labels, fixture.weights, {"signal", "level", "flag"});
        MatrixXd probabilities = classifier.predict_class_probabilities(fixture.test);
        auto predictions = classifier.predict(fixture.test);
        MatrixXd local_features = classifier.calculate_local_feature_contribution(fixture.test);
        CppDataFrame train_frame = make_numeric_frame(fixture.train);
        CppDataFrame test_frame = make_numeric_frame(fixture.test);
        APLRClassifier frame_classifier = classifier;
        frame_classifier.fit(train_frame, labels, fixture.weights);
        check("classifier discovers two categories", classifier.get_categories().size() == 2);
        check("classifier probability shape", probabilities.rows() == fixture.test.rows() && probabilities.cols() == 2);
        check("classifier probabilities normalize", ((probabilities.rowwise().sum().array() - 1.0).abs() < 1e-8).all());
        check("classifier predictions shape", predictions.size() == static_cast<size_t>(fixture.test.rows()));
        check("classifier local contribution shape", local_features.rows() == fixture.test.rows() && local_features.cols() == static_cast<Index>(classifier.get_unique_term_affiliations().size()));
        check("classifier dataframe probabilities match matrix", approximately_equal_matrix(probabilities, frame_classifier.predict_class_probabilities(test_frame), 1e-7));
        check("classifier dataframe predictions match matrix", predictions == frame_classifier.predict(test_frame));
        check("classifier dataframe contributions have expected shape", frame_classifier.calculate_local_feature_contribution(test_frame).rows() == fixture.test.rows());
        check("classifier predictions use known categories", std::all_of(predictions.begin(), predictions.end(), [&classifier](const std::string &value)
                                                                         { return std::find(classifier.categories.begin(), classifier.categories.end(), value) != classifier.categories.end(); }));
        check("classifier cv error is finite", std::isfinite(classifier.get_cv_error()));
        check("classifier validation steps are available", classifier.get_validation_error_steps().rows() > 0 && classifier.get_validation_error_steps().cols() > 0);
        check("classifier feature importance shape", classifier.get_feature_importance().size() == static_cast<Index>(classifier.get_unique_term_affiliations().size()));
        check("classifier logit models are available", classifier.get_logit_model(classifier.categories.front()).get_num_cv_folds() == classifier.cv_folds);
        classifier.clear_cv_results();
        check("classifier clears cv results", classifier.get_logit_model(classifier.categories.front()).get_num_cv_folds() == 0);
    }

    void multiclass_and_regressor_configuration()
    {
        auto fixture = make_regression_fixture();
        std::vector<std::string> labels;
        for (Index row = 0; row < fixture.response.size(); ++row)
            labels.push_back("class_" + std::to_string(row % 3));

        APLRClassifier classifier(8, 0.2, 11, 1, 2, 5, 0, 1, 6, 2, 2, 3);
        classifier.preprocess = false;
        classifier.fit(fixture.train, labels, fixture.weights);
        MatrixXd probabilities = classifier.predict_class_probabilities(fixture.test);
        check("multiclass classifier discovers all categories", classifier.get_categories().size() == 3);
        check("multiclass probability columns match categories", probabilities.cols() == 3);
        check("multiclass probabilities normalize", ((probabilities.rowwise().sum().array() - 1.0).abs() < 1e-8).all());
        check("multiclass unique affiliations are available", classifier.get_unique_term_affiliations().size() == classifier.get_base_predictors_in_each_unique_term_affiliation().size());

        APLRRegressor constrained = configured_regressor();
        constrained.fit(fixture.train, fixture.response, fixture.weights, {"signal", "level", "flag"}, MatrixXi(0, 0), {0}, {1, -1, 0}, {}, {{0, 1}}, {}, {0.5, 0.5, 0.5}, {0.01, 0.01, 0.01}, {0.02, 0.02, 0.02}, {2, 2, 2});
        check("regressor accepts predictor constraints", constrained.predict(fixture.test).size() == fixture.test.rows());
        double original_intercept = constrained.get_intercept();
        VectorXd before_shift = constrained.predict(fixture.test, false);
        constrained.set_intercept(original_intercept + 2.0);
        VectorXd after_shift = constrained.predict(fixture.test, false);
        check("regressor intercept setter shifts predictions", ((after_shift - before_shift).array() - 2.0).abs().maxCoeff() < 1e-8);
    }

    void parallel_and_hyperparameter_configuration()
    {
        auto fixture = make_regression_fixture();
        APLRRegressor serial = configured_regressor();
        APLRRegressor parallel = configured_regressor();
        serial.n_jobs = 1;
        parallel.n_jobs = 2;
        serial.fit(fixture.train, fixture.response, fixture.weights);
        parallel.fit(fixture.train, fixture.response, fixture.weights);
        check("parallel regressor matches serial predictions", approximately_equal_matrix(serial.predict(fixture.test), parallel.predict(fixture.test), 1e-7));
        check("parallel regressor matches serial feature importance", approximately_equal_matrix(serial.get_feature_importance(), parallel.get_feature_importance(), 1e-7));
        check("parallel regressor matches serial cv error", is_approximately_equal(serial.get_cv_error(), parallel.get_cv_error(), 1e-7));

        VectorXi groups(fixture.train.rows());
        for (Index row = 0; row < groups.size(); ++row)
            groups(row) = row % 3;
        APLRRegressor configured = configured_regressor("group_mse");
        configured.group_mse_by_prediction_bins = 3;
        configured.group_mse_cycle_min_obs_in_bin = 2;
        configured.boosting_steps_before_interactions_are_allowed = 1;
        configured.monotonic_constraints_ignore_interactions = true;
        configured.penalty_for_non_linearity = 0.1;
        configured.penalty_for_interactions = 0.1;
        configured.mean_bias_correction = true;
        configured.faster_convergence = true;
        configured.validation_ratio = 0.25;
        configured.validation_tuning_metric = "mse";
        configured.fit(fixture.train, fixture.response, fixture.weights, {}, MatrixXi(0, 0), {}, {}, groups, {{0, 1}}, {}, {0.2, 0.3, 0.4}, {0.01, 0.02, 0.03}, {0.04, 0.05, 0.06}, {2, 2, 2});
        check("configured regressor modes produce predictions", configured.predict(fixture.test).size() == fixture.test.rows());
        check("configured validation metric is reported", configured.get_validation_tuning_metric() == "mse");

        APLRRegressor custom_validation = configured_regressor();
        custom_validation.validation_tuning_metric = "custom_function";
        custom_validation.calculate_custom_validation_error_function = calculate_custom_loss;
        custom_validation.fit(fixture.train, fixture.response, fixture.weights);
        check("custom validation metric produces finite error", std::isfinite(custom_validation.get_cv_error()));

        std::vector<std::string> labels;
        for (Index row = 0; row < fixture.response.size(); ++row)
            labels.push_back(fixture.response(row) > fixture.response.mean() ? "high" : "low");
        APLRClassifier serial_classifier(10, 0.2, 7, 1, 3, 6, 0, 1, 10, 2, 2, 3);
        APLRClassifier parallel_classifier = serial_classifier;
        parallel_classifier.n_jobs = 2;
        serial_classifier.preprocess = false;
        parallel_classifier.preprocess = false;
        serial_classifier.fit(fixture.train, labels, fixture.weights);
        parallel_classifier.fit(fixture.train, labels, fixture.weights);
        check("parallel classifier matches serial probabilities", approximately_equal_matrix(serial_classifier.predict_class_probabilities(fixture.test), parallel_classifier.predict_class_probabilities(fixture.test), 1e-7));
        check("parallel classifier matches serial labels", serial_classifier.predict(fixture.test) == parallel_classifier.predict(fixture.test));
    }

    void cv_and_term_behavior()
    {
        auto fixture = make_regression_fixture();
        APLRRegressor model = configured_regressor();
        model.fit(fixture.train, fixture.response, fixture.weights);
        check("cv fold count", model.get_num_cv_folds() == 3);
        size_t validation_rows = 0;
        for (size_t fold = 0; fold < model.get_num_cv_folds(); ++fold)
        {
            check("cv fold has aligned data", model.get_cv_y(fold).size() == model.get_cv_validation_predictions(fold).size());
            validation_rows += model.get_cv_y(fold).size();
        }
        check("cv covers every observation", validation_rows == static_cast<size_t>(fixture.train.rows()));
        model.clear_cv_results();
        check("cv clear removes folds", model.get_num_cv_folds() == 0);

        Term term(0);
        term.split_point = 0.5;
        MatrixXd input(2, 1);
        input << 0.0, 1.0;
        VectorXd contribution = term.calculate(input);
        check("term evaluates both branches", contribution.size() == 2 && contribution(0) != contribution(1));
    }

    // Compares with a weighted least squares fit of an intercept and each possible term
    void split_point_search_finds_the_best_term()
    {
        const Index rows{60};
        MatrixXd x(rows, 2);
        VectorXd gradient(rows), weights(rows);
        for (Index row = 0; row < rows; ++row)
        {
            x(row, 0) = 1000.0 + static_cast<double>((row * 7) % 30);
            x(row, 1) = static_cast<double>(row % 4);
            weights[row] = 0.5 + static_cast<double>(row % 3);
            gradient[row] = 3.0 + 2.0 * std::max(x(row, 0) - 1012.0, 0.0) * (x(row, 1) > 1.0) + std::sin(static_cast<double>(row));
        }
        const Term given_term{1, std::vector<Term>(0), 1.0, true, 1.0};
        for (auto &term : {Term(0), Term(0, {given_term})})
        {
            Term estimated{term};
            estimated.estimate_split_point(x, gradient, weights, 300, 1.0, 5, false, 0.0, 0.0, 0.0, 1.0);

            double lowest_error{std::numeric_limits<double>::infinity()};
            double best_coefficient{0.0};
            double best_mean{0.0};
            for (int candidate = -1; candidate < 60; ++candidate)
            {
                Term alternative{term};
                if (candidate >= 0)
                {
                    alternative.split_point = 1000.0 + candidate / 2;
                    alternative.direction_right = candidate % 2 == 1;
                    double rows_in_split{0.0};
                    double rows_not_in_split{0.0};
                    for (Index row = 0; row < rows; ++row)
                    {
                        if (term.given_terms.size() > 0 && x(row, 1) <= 1.0)
                            continue;
                        bool is_in_split{alternative.direction_right ? x(row, 0) > alternative.split_point : x(row, 0) < alternative.split_point};
                        (is_in_split ? rows_in_split : rows_not_in_split) += 1.0;
                    }
                    if (rows_in_split < 5.0 || rows_not_in_split < 5.0)
                        continue;
                }
                const ArrayXd values{alternative.calculate(x).array()};
                const double mean{(values * weights.array()).sum() / weights.sum()};
                const double gradient_mean{gradient.dot(weights) / weights.sum()};
                const double coefficient{((values - mean) * (gradient.array() - gradient_mean) * weights.array()).sum() / ((values - mean).square() * weights.array()).sum()};
                const double error{((gradient.array() - gradient_mean - coefficient * (values - mean)).square() * weights.array()).sum()};
                if (error < lowest_error)
                {
                    lowest_error = error;
                    best_coefficient = coefficient;
                    best_mean = mean;
                }
            }
            check("split point search finds the lowest error", is_approximately_equal(estimated.split_point_search_errors_sum, lowest_error, 1e-8));
            check("split point search finds the least squares coefficient", is_approximately_equal(estimated.coefficient, best_coefficient, 1e-8));
            check("split point search finds the average value of the term", is_approximately_equal(estimated.mean_of_values, best_mean, 1e-8));
        }
    }

    void training_cache_does_not_influence_estimates()
    {
        const Eigen::Index rows{200};
        MatrixXd x(rows, 2);
        VectorXd gradient(rows);
        VectorXd weights(rows);
        for (Eigen::Index i = 0; i < rows; ++i)
        {
            x(i, 0) = static_cast<double>((i * 37) % 23) - 11.0; // Has ties
            x(i, 1) = std::sin(static_cast<double>(i));
            weights[i] = 0.5 + static_cast<double>(i % 3);
        }

        TrainingCache cache{x, 20};
        const Term given_term{1, std::vector<Term>(0), 0.1, true, 1.0};
        std::vector<Term> cached{Term(0), Term(1), Term(0, {given_term})};
        std::vector<Term> uncached{cached};
        bool identical{true};
        for (int step = 0; step < 3; ++step)
        {
            for (Eigen::Index i = 0; i < rows; ++i)
                gradient[i] = std::max(x(i, 0), 1.0) * (x(i, 1) > 0.1 ? 1.0 : 0.2) + std::cos(static_cast<double>(i * (step + 1)));
            cache.begin_estimation(gradient, weights);
            for (size_t i = 0; i < cached.size(); ++i)
            {
                cached[i].estimate_split_point(x, gradient, weights, 20, 0.5, 5, false, 0.0, 0.0, 0.0001, 1.0, false, &cache);
                uncached[i].estimate_split_point(x, gradient, weights, 20, 0.5, 5, false, 0.0, 0.0, 0.0001, 1.0);
                identical = identical && cached[i] == uncached[i] && cached[i].coefficient == uncached[i].coefficient &&
                            cached[i].split_point_search_errors_sum == uncached[i].split_point_search_errors_sum &&
                            std::isfinite(cached[i].split_point_search_errors_sum);
            }
        }
        check("training cache does not influence estimates", identical);
    }

    void ridge_bins_and_interactions()
    {
        MatrixXd x(12, 1);
        VectorXd gradient(12), weights = VectorXd::Ones(12);
        for (Index row = 0; row < x.rows(); ++row)
        {
            x(row, 0) = static_cast<double>(row);
            gradient(row) = 0.5 * row;
        }
        Term unregularized(0), regularized(0);
        unregularized.estimate_split_point(x, gradient, weights, 4, 0.5, 2, false, 0.0, 0.0, 0.0, 1.0);
        regularized.estimate_split_point(x, gradient, weights, 4, 0.5, 2, false, 0.0, 0.0, 10.0, 1.0);
        PredictorBins one_bin_per_value{calculate_predictor_bins(x.col(0), 300)};
        check("each distinct value gets a bin when there are enough bins", one_bin_per_value.size() == 12 && one_bin_per_value.lower == one_bin_per_value.upper && one_bin_per_value.has_zero);
        PredictorBins few_bins{calculate_predictor_bins(x.col(0), 4)};
        check("bins are of equal size", few_bins.lower == std::vector<double>{0.0, 3.0, 6.0, 9.0} && few_bins.upper == std::vector<double>{2.0, 5.0, 8.0, 11.0});
        VectorXd tied_values(6);
        tied_values << 1.0, 1.0, 1.0, 1.0, 2.0, 3.0;
        PredictorBins tied_bins{calculate_predictor_bins(tied_values, 2)};
        check("bins never split equal values", tied_bins.size() == 2 && tied_bins.lower == std::vector<double>{1.0, 2.0} && tied_bins.upper == std::vector<double>{1.0, 3.0});
        check("ridge penalty produces finite coefficient", std::isfinite(unregularized.coefficient) && std::isfinite(regularized.coefficient));
        check("ridge penalty affects coefficient estimation", !is_approximately_equal(unregularized.coefficient, regularized.coefficient, 1e-8));

        auto fixture = make_regression_fixture();
        VectorXd interaction_response(fixture.response.size());
        for (Index row = 0; row < interaction_response.size(); ++row)
            interaction_response(row) = fixture.train(row, 0) * fixture.train(row, 1) + fixture.train(row, 2);
        APLRRegressor interaction_model(30, 0.5, 17, "mse", "identity", 1, 2, 6, 0, 2, 100, 2, 2, 4);
        interaction_model.penalty_for_interactions = 0.0;
        interaction_model.max_interaction_level = 2;
        interaction_model.fit(fixture.train, interaction_response, fixture.weights, {"signal", "level", "flag"}, MatrixXi(0, 0), {}, {}, {}, {{0, 1}}, {}, {}, {}, {});
        bool has_interaction = false;
        bool interactions_obey_constraint = true;
        for (Term &term : interaction_model.terms)
        {
            if (term.get_interaction_level() > 0)
            {
                has_interaction = true;
                std::set<size_t> used_predictors{term.base_term};
                for (const Term &given_term : term.given_terms)
                    used_predictors.insert(given_term.base_term);
                for (size_t predictor : used_predictors)
                    interactions_obey_constraint = interactions_obey_constraint && (predictor == 0 || predictor == 1);
            }
        }
        check("model builds interaction terms", has_interaction);
        check("interaction constraints restrict predictors", interactions_obey_constraint);
    }

    void validation_and_edge_cases()
    {
        auto fixture = make_regression_fixture();
        auto throws_fit = [&fixture](APLRRegressor &model, const VectorXd &response = VectorXd(0), const VectorXd &weights = VectorXd(0))
        {
            model.fit(fixture.train, response.size() == 0 ? fixture.response : response, weights);
        };
        APLRRegressor invalid_loss = configured_regressor();
        invalid_loss.loss_function = "unknown";
        bool threw = false;
        try
        {
            throws_fit(invalid_loss);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("regressor rejects unknown loss", threw);

        APLRRegressor invalid_link = configured_regressor();
        invalid_link.link_function = "unknown";
        threw = false;
        try
        {
            throws_fit(invalid_link);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("regressor rejects unknown link", threw);

        APLRRegressor invalid_m = configured_regressor();
        invalid_m.m = 0;
        threw = false;
        try
        {
            throws_fit(invalid_m);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("regressor rejects zero boosting steps", threw);

        APLRRegressor invalid_quantile = configured_regressor("quantile");
        invalid_quantile.quantile = 1.1;
        threw = false;
        try
        {
            throws_fit(invalid_quantile);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("regressor rejects invalid quantile", threw);

        APLRRegressor invalid_dispersion = configured_regressor("tweedie");
        invalid_dispersion.dispersion_parameter = 1.0;
        threw = false;
        try
        {
            throws_fit(invalid_dispersion);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("regressor rejects invalid dispersion", threw);

        APLRRegressor invalid_ratio = configured_regressor();
        invalid_ratio.validation_ratio = 1.0;
        threw = false;
        try
        {
            throws_fit(invalid_ratio);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("regressor rejects invalid validation ratio", threw);

        VectorXd short_response = fixture.response.head(fixture.response.size() - 1);
        APLRRegressor mismatched = configured_regressor();
        threw = false;
        try
        {
            throws_fit(mismatched, short_response);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("regressor rejects response length mismatch", threw);
        VectorXd negative_weights = VectorXd::Ones(fixture.response.size());
        negative_weights[0] = -1.0;
        APLRRegressor invalid_weights = configured_regressor();
        threw = false;
        try
        {
            throws_fit(invalid_weights, fixture.response, negative_weights);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("regressor rejects negative sample weights", threw);

        APLRClassifier untrained;
        threw = false;
        try
        {
            untrained.predict(fixture.test);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("classifier rejects prediction before fit", threw);
        std::vector<std::string> one_class(fixture.response.size(), "only");
        threw = false;
        try
        {
            untrained.fit(fixture.train, one_class);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("classifier rejects one category", threw);
        std::vector<std::string> short_labels(fixture.response.size() - 1, "a");
        short_labels.back() = "b";
        threw = false;
        try
        {
            untrained.fit(fixture.train, short_labels);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("classifier rejects label length mismatch", threw);

        Preprocessor preprocessor;
        CppDataFrame frame;
        frame.add_column("number", std::vector<double>{1.0, 2.0});
        threw = false;
        try
        {
            preprocessor.fit(frame, VectorXd::Ones(1));
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("preprocessor rejects weight length mismatch", threw);
        CppDataFrame categories;
        categories.add_column("kind", std::vector<std::string>{"a", "b"});
        preprocessor.fit(categories, VectorXd::Ones(2));
        auto unknown = preprocessor.transform(CppDataFrame(categories));
        check("preprocessor encodes unknown categories", unknown.first.rows() == 2);

        Term parent(0);
        parent.split_point = 0.5;
        parent.direction_right = true;
        Term interaction(1, {parent});
        MatrixXd interaction_input(2, 2);
        interaction_input << 0.0, 1.0, 1.0, 1.0;
        VectorXd masked = interaction.calculate(interaction_input);
        check("term interaction masks inactive rows", is_approximately_zero(masked[0]) && !is_approximately_zero(masked[1]));
        Term zero_rate(0);
        zero_rate.estimate_split_point(fixture.train, fixture.response, fixture.weights, 4, 0.0, 2, false, 0.0, 0.0, 0.0, 1.0);
        check("term zero learning rate makes term ineligible", zero_rate.ineligible_boosting_steps == std::numeric_limits<size_t>::max());

        ThreadPool pool(1);
        auto failed_task = pool.enqueue([]() -> int
                                        { throw std::runtime_error("task failure"); });
        threw = false;
        try
        {
            failed_task.get();
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("thread pool propagates task exceptions", threw);
    }

    void time_limit_behavior()
    {
        auto fixture = make_regression_fixture();
        std::vector<std::string> names{"signal", "level", "flag"};
        check("regressor time limit defaults to nan", std::isnan(APLRRegressor().time_limit));
        check("classifier time limit defaults to nan", std::isnan(APLRClassifier().time_limit));

        APLRRegressor unlimited = configured_regressor();
        unlimited.fit(fixture.train, fixture.response, fixture.weights, names);
        APLRRegressor generous = configured_regressor();
        generous.time_limit = 1e6;
        generous.fit(fixture.train, fixture.response, fixture.weights, names);
        check("generous time limit leaves the fit unchanged", approximately_equal_matrix(unlimited.predict(fixture.test), generous.predict(fixture.test)));

        APLRRegressor limited = configured_regressor();
        limited.time_limit = 0.0;
        limited.fit(fixture.train, fixture.response, fixture.weights, names);
        check("time limit stops after the first boosting step", limited.get_optimal_m() == 1);
        check("time limited regressor still predicts", !matrix_has_nan_or_infinite_elements(limited.predict(fixture.test)));
        APLRRegressor copied = limited;
        APLRRegressor assigned = configured_regressor();
        assigned = limited;
        check("copying preserves the time limit", copied.time_limit == 0.0 && assigned.time_limit == 0.0);

        std::vector<std::string> labels;
        for (Index row = 0; row < fixture.response.size(); ++row)
            labels.push_back(fixture.response(row) > fixture.response.mean() ? "high" : "low");
        APLRClassifier classifier(12, 0.2, 7, 1, 3, 6, 0, 1, 10, 2, 2, 3);
        classifier.preprocess = false;
        classifier.time_limit = 0.0;
        classifier.fit(fixture.train, labels, fixture.weights, names);
        bool every_logit_model_stopped{true};
        for (auto &category : classifier.get_categories())
            every_logit_model_stopped = every_logit_model_stopped && classifier.get_logit_model(category).get_optimal_m() == 1;
        check("classifier time limit reaches every logit model", every_logit_model_stopped);
        check("time limited classifier still predicts", !matrix_has_nan_or_infinite_elements(classifier.predict_class_probabilities(fixture.test)));

        APLRRegressor negative = configured_regressor();
        negative.time_limit = -1.0;
        bool threw{false};
        try
        {
            negative.fit(fixture.train, fixture.response, fixture.weights, names);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("regressor rejects negative time limit", threw);

        APLRClassifier negative_classifier(12, 0.2, 7, 1, 3, 6, 0, 1, 10, 2, 2, 3);
        negative_classifier.preprocess = false;
        negative_classifier.time_limit = -1.0;
        threw = false;
        try
        {
            negative_classifier.fit(fixture.train, labels, fixture.weights, names);
        }
        catch (const std::runtime_error &)
        {
            threw = true;
        }
        check("classifier rejects negative time limit", threw);
    }

    void memory_safety()
    {
        const double nan{std::numeric_limits<double>::quiet_NaN()};
        VectorXd values_with_nan(40);
        for (Index i = 0; i < values_with_nan.size(); ++i)
            values_with_nan[i] = i % 3 == 0 ? nan : static_cast<double>(40 - i);
        VectorXi sorted_indexes{sort_indexes_ascending(values_with_nan)};
        check("sorting places NaN last", sorted_indexes.size() == 40 && sorted_indexes[0] == 38 && std::isnan(values_with_nan[sorted_indexes[39]]));

        ThreadPool pool(3);
        std::vector<std::future<int>> results;
        for (int i = 0; i < 50; ++i)
            results.push_back(pool.enqueue([i]
                                           { return i; }));
        int sum{0};
        for (auto &result : results)
            sum += result.get();
        check("thread pool completes all tasks", sum == 1225);

        const RegressionFixture fixture{make_regression_fixture()};
        APLRRegressor model;
        model.m = 20;
        model.n_jobs = 2;
        model.cv_folds = 2;
        auto fit_fails = [&](const VectorXi &group)
        {
            try
            {
                model.fit(fixture.train, fixture.response, fixture.weights, {}, MatrixXi(0, 0), {}, {}, group);
            }
            catch (const std::runtime_error &)
            {
                return true;
            }
            return false;
        };
        model.loss_function = "group_mse";
        check("group with incorrect length is rejected", fit_fails(VectorXi::Zero(5)));
        model.loss_function = "custom_function";
        model.calculate_custom_loss_function = calculate_custom_loss;
        model.calculate_custom_negative_gradient_function = [](const VectorXd &y, const VectorXd &, const VectorXi &, const MatrixXd &)
        { return VectorXd(VectorXd::Zero(y.size() - 1)); };
        check("custom gradient with incorrect length is rejected", fit_fails(VectorXi(0)));
        bool prediction_fails{false};
        try
        {
            model.predict(fixture.test);
        }
        catch (const std::runtime_error &)
        {
            prediction_fails = true;
        }
        check("model is untrained after a failed fit", prediction_fails);
        model.loss_function = "mse";
        check("model can be fitted after a failed fit", !fit_fails(VectorXi(0)));
        APLRRegressor new_model;
        new_model.m = 20;
        new_model.n_jobs = 2;
        new_model.cv_folds = 2;
        new_model.fit(fixture.train, fixture.response, fixture.weights);
        check("failed fit does not influence a later fit", approximately_equal_matrix(model.predict(fixture.test), new_model.predict(fixture.test), 0.0));
    }

    template <typename Callable>
    bool throws(Callable callable)
    {
        try
        {
            callable();
        }
        catch (const std::exception &)
        {
            return true;
        }
        return false;
    }

    struct SplineFixture
    {
        MatrixXd x{400, 4}; // The last predictor has two values
        VectorXd response{400};
        MatrixXi folds{400, 2};
        std::vector<std::string> labels;
    };

    // Does not use distributions from the standard library, because these differ between platforms
    SplineFixture make_spline_fixture()
    {
        SplineFixture fixture;
        std::mt19937 generator{1};
        auto uniform = [&]()
        { return 2.0 * static_cast<double>(generator()) / 4294967296.0 - 1.0; };
        for (Index row = 0; row < fixture.x.rows(); ++row)
        {
            for (Index column = 0; column < 4; ++column)
                fixture.x(row, column) = uniform();
            fixture.x(row, 3) = fixture.x(row, 3) > 0.0 ? 1.0 : 0.0;
            fixture.response[row] = std::sin(3.0 * fixture.x(row, 0)) + 2.0 * fixture.x(row, 1) * fixture.x(row, 2) + fixture.x(row, 3) + 0.1 * uniform();
            fixture.folds(row, 0) = row % 2 ? 1 : -1;
            fixture.folds(row, 1) = -fixture.folds(row, 0);
            fixture.labels.push_back(fixture.response[row] > 0.5 ? "high" : "low");
        }
        return fixture;
    }

    APLRRegressor spline_regressor()
    {
        APLRRegressor model;
        model.term_type = "spline";
        model.m = 300;
        model.n_jobs = 1;
        return model;
    }

    double calculate_relative_error(const VectorXd &y, const VectorXd &predictions)
    {
        return (y - predictions).squaredNorm() / (y.array() - y.mean()).matrix().squaredNorm();
    }

    std::set<std::vector<size_t>> get_used_predictors(APLRRegressor &model)
    {
        std::set<std::vector<size_t>> output;
        for (auto &predictors : model.get_base_predictors_in_each_unique_term_affiliation())
        {
            std::vector<size_t> sorted{predictors};
            std::sort(sorted.begin(), sorted.end());
            output.insert(sorted);
        }
        return output;
    }

    void spline_scales_and_bins()
    {
        VectorXd uniform{VectorXd::LinSpaced(101, -1.0, 1.0)};
        check("predictor without long tails is not transformed", SplineScale(uniform).scale == 0.0 && SplineScale(uniform).transform(0.3) == 0.3);
        const VectorXd long_tail{(8.0 * uniform).array().exp()};
        const SplineScale scale(long_tail);
        const VectorXd transformed{scale.transform(long_tail)};
        bool is_inverted{true};
        for (Index i = 0; i < long_tail.size(); ++i)
            is_inverted = is_inverted && std::fabs(scale.transform_back(transformed[i]) / long_tail[i] - 1.0) < 1e-8;
        check("predictor with a long tail is transformed", scale.scale > 0.0);
        check("transformation can be inverted", is_inverted);
        check("transformation is increasing", (transformed.tail(100) - transformed.head(100)).minCoeff() > 0.0);

        VectorXd x(6), weights(6);
        x << 3.0, 1.0, 2.0, 1.0, 3.0, 2.0;
        weights.setOnes();
        const SplineBins bins(x, weights, 10);
        check("each distinct value gets a spline bin", bins.size() == 3 && bins.bin_of_row == std::vector<int>{2, 0, 1, 0, 2, 1} && bins.mean_value == Vector3d(1.0, 2.0, 3.0));
        const SplineBins few_bins(uniform, VectorXd::Ones(101), 10);
        check("number of spline bins is limited", few_bins.size() == 10 && few_bins.min_value == -1.0 && few_bins.max_value == 1.0);
        weights[2] = 3.0;
        x[5] = 3.0;
        // Rows with the values 1 and 2 are merged only when there are too few bins
        const SplineBins two_bins(x, weights, 2);
        check("spline bins use weighted means", two_bins.size() == 2 && std::fabs(two_bins.mean_value[0] * 5.0 + two_bins.mean_value[1] * 3.0 - 17.0) < 1e-9);
    }

    // Compares with a calculation that uses dense matrices
    void smoothing_spline_solver()
    {
        const Index size{40};
        VectorXd knots(size), weights(size), response(size);
        for (Index i = 0; i < size; ++i)
        {
            knots[i] = static_cast<double>(i) + 0.3 * std::sin(static_cast<double>(i));
            weights[i] = 1.0 + static_cast<double>(i % 3);
            response[i] = std::sin(0.2 * knots[i]) + 0.3 * std::cos(5.0 * static_cast<double>(i));
        }
        weights /= weights.sum();
        const double range{knots[size - 1] - knots[0]};
        const VectorXd h{(knots.tail(size - 1) - knots.head(size - 1)) / range};
        MatrixXd q{MatrixXd::Zero(size, size - 2)}, r{MatrixXd::Zero(size - 2, size - 2)};
        for (Index i = 0; i < size - 2; ++i)
        {
            q(i, i) = 1.0 / h[i];
            q(i + 1, i) = -1.0 / h[i] - 1.0 / h[i + 1];
            q(i + 2, i) = 1.0 / h[i + 1];
            r(i, i) = (h[i] + h[i + 1]) / 3.0;
            if (i + 1 < size - 2)
                r(i, i + 1) = r(i + 1, i) = h[i + 1] / 6.0;
        }
        const MatrixXd penalty_matrix{q * r.partialPivLu().solve(MatrixXd(q.transpose()))};

        SmoothingSplineSolver solver(knots);
        for (double degrees_of_freedom : {1.5, 3.0, 12.0})
        {
            const double penalty{find_spline_penalty(degrees_of_freedom + 1.0, [&](double value)
                                                     {
                solver.factorize(weights, value);
                return solver.calculate_degrees_of_freedom(value); })};
            solver.factorize(weights, penalty);
            solver.solve(response, weights, penalty);
            const MatrixXd system{MatrixXd(weights.asDiagonal()) + penalty * penalty_matrix};
            const MatrixXd smoother{system.partialPivLu().solve(MatrixXd(weights.asDiagonal()))};
            check("smoothing spline has the wanted degrees of freedom", std::fabs(smoother.trace() - degrees_of_freedom - 1.0) < 1e-5);
            check("smoothing spline is the same as with dense matrices", approximately_equal_matrix(solver.fitted, smoother * response, 1e-7));
            check("second derivatives of smoothing spline are consistent", approximately_equal_matrix(solver.second_derivatives, calculate_second_derivatives(knots, solver.fitted), 1e-7));
        }
        bool too_few_knots_fail{throws([]
                                       { SmoothingSplineSolver(VectorXd::LinSpaced(2, 0.0, 1.0)); })};
        check("smoothing spline needs three knots", too_few_knots_fail);
    }

    void tensor_spline_solver()
    {
        const VectorXd bins{VectorXd::LinSpaced(30, -1.0, 1.0)};
        const TensorMargin margin(bins, 8, -1.0, 1.0);
        check("tensor margin limits the number of knots", margin.knots.size() == 8 && margin.basis.rows() == 30 && margin.basis.cols() == 8);
        check("tensor margin represents linear effects", approximately_equal_matrix(margin.basis * margin.knots, bins) && margin.penalty.norm() > 0.0 && (margin.penalty * margin.knots).norm() < 1e-8 * margin.penalty.norm());

        const MatrixXd weights{MatrixXd::Constant(30, 30, 1.0 / 900.0)};
        const MatrixXd surface{bins * bins.transpose()};
        const TensorSplineSolver solver(margin, margin, weights, 6.0, 0.0);
        check("tensor spline solver is valid", solver.is_valid);
        if (!solver.is_valid)
            return;
        // Products of linear effects are not penalized
        const MatrixXd fitted{margin.basis * solver.fit(margin, margin, surface.cwiseProduct(weights)) * margin.basis.transpose()};
        check("tensor spline represents products of linear effects", approximately_equal_matrix(fitted, surface, 1e-4));
        double trace{0.0};
        for (Index i = 0; i < 30; ++i)
            for (Index j = 0; j < 30; ++j)
            {
                MatrixXd response{MatrixXd::Zero(30, 30)};
                response(i, j) = weights(i, j);
                trace += margin.basis.row(i) * solver.fit(margin, margin, response) * margin.basis.row(j).transpose();
            }
        check("tensor spline has the wanted degrees of freedom", std::fabs(trace - 7.0) < 0.01);
        check("tensor spline solver without weights is not valid", !TensorSplineSolver(margin, margin, MatrixXd::Zero(30, 30), 6.0, 0.0).is_valid);

        const TensorMargin constant{TensorMargin::constant()};
        const VectorXd wave{(3.0 * bins.array()).sin()};
        const TensorSplineSolver main_effect(margin, constant, MatrixXd::Constant(30, 1, 1.0 / 30.0), 5.0, 0.0);
        MatrixXd values{main_effect.fit(margin, constant, wave / 30.0)};
        check("fit without constraint is not monotonic", (margin.slopes * values).minCoeff() < -1e-3);
        ActiveConstraints active;
        main_effect.make_monotonic(margin, constant, 1, 0, MatrixXd::Zero(8, 1), active, values);
        check("fit with constraint is monotonic", (margin.slopes * values).minCoeff() > -1e-9 && values(7, 0) > values(0, 0));
    }

    void spline_regression()
    {
        const SplineFixture fixture{make_spline_fixture()};
        APLRRegressor model{spline_regressor()};
        model.fit(fixture.x, fixture.response, VectorXd(0), {"a", "b", "c", "d"}, fixture.folds);
        const VectorXd predictions{model.predict(fixture.x)};
        check("spline model has terms", model.terms.size() > 0);
        check("spline model fits the data", calculate_relative_error(fixture.response, predictions) < 0.03);
        const auto used_predictors = get_used_predictors(model);
        check("spline model finds the effects", used_predictors.count({0}) == 1 && used_predictors.count({1, 2}) == 1 && used_predictors.count({3}) == 1);
        check("spline model has one term for each effect", used_predictors.size() == model.terms.size());
        bool kinds_are_correct{true};
        for (auto &term : model.terms)
            kinds_are_correct = kinds_are_correct && (term.spline ? (term.spline->is_interaction() == (term.get_interaction_level() == 1)) : (term.base_term == 3 && term.get_interaction_level() == 0));
        check("only predictors with two values have ordinary coefficients", kinds_are_correct);

        const VectorXd sum_of_contributions{model.calculate_local_term_contribution(fixture.x).rowwise().sum()};
        check("spline predictions are the intercept plus contributions", approximately_equal_matrix(model.predict(fixture.x, false), (sum_of_contributions.array() + model.get_intercept()).matrix(), 1e-8));

        // The formulas give the same values as the splines
        bool formulas_are_correct{true};
        for (auto &term : model.terms)
        {
            if (!term.spline)
                continue;
            const MatrixXd pieces{term.spline->calculate_pieces()};
            const VectorXd values{term.calculate(fixture.x)};
            const bool is_interaction{term.spline->is_interaction()};
            for (Index row = 0; row < 50; ++row)
            {
                const double x1{fixture.x(row, term.base_term)};
                const double x2{is_interaction ? fixture.x(row, term.given_terms[0].base_term) : 0.0};
                bool is_found{false};
                for (Index piece = 0; piece < pieces.rows() && !is_found; ++piece)
                {
                    const RowVectorXd p{pieces.row(piece)};
                    is_found = p[0] <= x1 && x1 <= p[1] && (!is_interaction || (p[5] <= x2 && x2 <= p[6]));
                    if (!is_found)
                        continue;
                    const double d1{x1 - p[4]}, d2{is_interaction ? x2 - p[9] : 0.0}; // No predictor has a long tail
                    double value{0.0};
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < (is_interaction ? 4 : 1); ++j)
                            value += p[is_interaction ? 10 + 4 * i + j : 5 + i] * std::pow(d1, i) * std::pow(d2, j);
                    formulas_are_correct = formulas_are_correct && std::fabs(value - values[row]) < 1e-8;
                }
                formulas_are_correct = formulas_are_correct && is_found;
            }
        }
        check("spline formulas give the values of the terms", formulas_are_correct);

        APLRRegressor copied(model);
        APLRRegressor assigned;
        assigned = model;
        check("copies of spline models are identical", approximately_equal_matrix(copied.predict(fixture.x), predictions, 0.0) && approximately_equal_matrix(assigned.predict(fixture.x), predictions, 0.0) && assigned.term_type == "spline");
        APLRRegressor with_threads{spline_regressor()};
        with_threads.n_jobs = 3;
        with_threads.fit(fixture.x, fixture.response, VectorXd(0), {"a", "b", "c", "d"}, fixture.folds);
        check("threads do not change spline models", approximately_equal_matrix(with_threads.predict(fixture.x), predictions, 0.0));
    }

    void spline_options()
    {
        const SplineFixture fixture{make_spline_fixture()};
        auto fit = [&](APLRRegressor &model, const std::vector<int> &monotonic_constraints = {}, const std::vector<std::vector<size_t>> &interaction_constraints = {})
        { model.fit(fixture.x, fixture.response, VectorXd(0), {}, fixture.folds, {}, monotonic_constraints, VectorXi(0), interaction_constraints); };
        auto get_interactions = [&](APLRRegressor &model)
        {
            size_t interactions{0};
            for (auto &predictors : get_used_predictors(model))
                interactions += predictors.size() == 2;
            return interactions;
        };
        check("splines are not used by default", APLRRegressor().term_type == "aplr" && APLRClassifier().term_type == "aplr");
        check("default degrees of freedom", APLRRegressor().spline_degrees_of_freedom == 0.0 && APLRRegressor().interaction_degrees_of_freedom_multiplier == 2.0 && APLRClassifier().spline_degrees_of_freedom == 0.0 && APLRClassifier().interaction_degrees_of_freedom_multiplier == 2.0 && APLRRegressor().interaction_degrees_of_freedom == 0.0 && APLRClassifier().interaction_degrees_of_freedom == 0.0);

        APLRRegressor model{spline_regressor()};
        fit(model);
        const VectorXd predictions{model.predict(fixture.x)};
        model.max_interaction_level = 3;
        fit(model);
        check("higher interaction levels give the same spline model", approximately_equal_matrix(model.predict(fixture.x), predictions, 0.0));
        model.max_interaction_level = 0;
        fit(model);
        check("spline model without interactions", get_interactions(model) == 0 && model.terms.size() > 0);
        model = spline_regressor();
        model.max_interactions = 1;
        fit(model);
        check("max_interactions limits spline models", get_interactions(model) == 1);
        model = spline_regressor();
        model.max_terms = 2;
        fit(model);
        check("max_terms limits spline models", model.terms.size() == 2);
        model = spline_regressor();
        fit(model, {}, {{0, 1}, {2, 3}});
        const auto used_predictors = get_used_predictors(model);
        check("interaction constraints apply to splines", used_predictors.count({1, 2}) == 0 && used_predictors.count({0, 2}) == 0 && used_predictors.count({0, 3}) == 0 && used_predictors.count({1, 3}) == 0);

        model = spline_regressor();
        fit(model, {1, 0, 0, 0});
        bool is_monotonic{true};
        for (Index row = 0; row < 20; ++row)
        {
            MatrixXd line{fixture.x.row(row).replicate(200, 1)};
            line.col(0) = VectorXd::LinSpaced(200, -1.2, 1.2);
            const VectorXd effect{model.predict(line)};
            is_monotonic = is_monotonic && (effect.tail(199) - effect.head(199)).minCoeff() >= -1e-9;
        }
        check("monotonic constraints apply to splines", is_monotonic && model.terms.size() > 0);

        double lowest_curvature{std::numeric_limits<double>::infinity()};
        bool is_smoother{true};
        for (double degrees_of_freedom : {12.0, 3.0, 1.2})
        {
            model = spline_regressor();
            model.m = 1; // Early stopping would otherwise adjust to the degrees of freedom
            model.max_interaction_level = 0;
            model.spline_degrees_of_freedom = degrees_of_freedom;
            fit(model);
            check("first spline is found", model.terms.size() == 1 && model.terms[0].spline);
            if (model.terms.empty() || !model.terms[0].spline)
                return;
            const double curvature{model.terms[0].spline->d2.norm()};
            is_smoother = is_smoother && curvature < lowest_curvature;
            lowest_curvature = curvature;
        }
        check("fewer degrees of freedom give smoother splines", is_smoother);

        for (int option = 0; option < 2; ++option)
        {
            model = spline_regressor();
            (option == 0 ? model.num_first_steps_with_linear_effects_only : model.boosting_steps_before_interactions_are_allowed) = 20;
            fit(model);
            check("spline model can start with simple effects", calculate_relative_error(fixture.response, model.predict(fixture.x)) < 0.04);
            model.m = 20;
            fit(model);
            bool is_simple{get_interactions(model) == 0 && model.terms.size() > 0};
            for (auto &term : model.terms)
                is_simple = is_simple && (option == 1 || !term.spline);
            check("only simple effects are used in the first spline steps", is_simple);
        }

        model = spline_regressor();
        model.num_first_steps_with_linear_effects_only = 20;
        fit(model);
        std::set<size_t> main_effects;
        bool effects_are_merged{true};
        for (auto &term : model.terms)
            effects_are_merged = effects_are_merged && (term.get_interaction_level() > 0 || main_effects.insert(term.base_term).second);
        check("a predictor does not have both a linear effect and a spline", effects_are_merged && main_effects.count(0) == 1);

        const VectorXd positive_response{(0.5 * fixture.response.array()).exp()};
        for (const std::string loss : {"mae", "huber", "poisson", "gamma", "tweedie"})
        {
            model = spline_regressor();
            model.loss_function = loss;
            model.link_function = loss == "mae" || loss == "huber" ? "identity" : "log";
            model.fit(fixture.x, positive_response, VectorXd(0), {}, fixture.folds);
            check("spline model with loss " + loss, calculate_relative_error(positive_response, model.predict(fixture.x)) < 0.1);
        }

        model = spline_regressor();
        model.time_limit = 0.0;
        fit(model);
        check("time limit applies to splines", model.get_optimal_m() == 1);

        std::vector<std::pair<std::string, std::function<void(APLRRegressor &)>>> invalid{
            {"term_type", [](APLRRegressor &m)
             { m.term_type = "unknown"; }},
            {"interaction_knots", [](APLRRegressor &m)
             { m.interaction_knots = 1; }},
            {"spline_degrees_of_freedom", [](APLRRegressor &m)
             { m.spline_degrees_of_freedom = 0.9; }},
            {"negative spline_degrees_of_freedom", [](APLRRegressor &m)
             { m.spline_degrees_of_freedom = -1.0; }},
            {"interaction_degrees_of_freedom_multiplier", [](APLRRegressor &m)
             { m.interaction_degrees_of_freedom_multiplier = std::numeric_limits<double>::quiet_NaN(); }},
            {"interaction_degrees_of_freedom", [](APLRRegressor &m)
             { m.interaction_degrees_of_freedom = 0.5; }},
            {"zero interaction_degrees_of_freedom_multiplier", [](APLRRegressor &m)
             { m.interaction_degrees_of_freedom_multiplier = 0.0; }}};
        for (auto &parameter : invalid)
            check("invalid " + parameter.first + " is rejected", throws([&]
                                                                        {
                APLRRegressor invalid_model{spline_regressor()};
                parameter.second(invalid_model);
                fit(invalid_model); }));
        check("prioritized predictors are rejected for splines", throws([&]
                                                                        { spline_regressor().fit(fixture.x, fixture.response, VectorXd(0), {}, fixture.folds, {0}); }));
    }

    void automatic_degrees_of_freedom()
    {
        const MatrixXi no_folds(0, 0);
        VectorXd y(6);
        y << 2.0, 0.0, 1.0, 0.0, 3.0, 0.0;
        check("effective observations without weights", calculate_effective_observations(y, VectorXd(0), no_folds) == 3.0);
        check("effective observations with equal weights", is_approximately_equal(calculate_effective_observations(y, VectorXd::Constant(6, 0.1), no_folds), 3.0));
        check("effective observations with a constant response", calculate_effective_observations(VectorXd::Constant(6, 1.0), VectorXd(0), no_folds) == 0.0);
        VectorXd weights(6);
        weights << 1.0, 1.0, 2.0, 1.0, 3.0, 1.0;
        check("effective observations with weights", is_approximately_equal(calculate_effective_observations(y, weights, no_folds), 36.0 / 14.0));
        check("effective observations do not depend on the scale of the weights", is_approximately_equal(calculate_effective_observations(y, 7.0 * weights, no_folds), 36.0 / 14.0));
        weights << 1.0, 0.0, 1.0, 0.0, 0.0, 1.0;
        check("observations without weight are not counted", is_approximately_equal(calculate_effective_observations(y, weights, no_folds), 2.0));
        MatrixXi unused_rows{MatrixXi::Constant(6, 2, 1)};
        unused_rows.row(0).setZero();
        unused_rows(2, 0) = 0;
        check("observations that are not used in any fold are not counted", calculate_effective_observations(y, VectorXd(0), unused_rows) == 2.0);

        check("automatic degrees of freedom", calculate_automatic_spline_degrees_of_freedom(299.9) == 3.0 && calculate_automatic_spline_degrees_of_freedom(300.0) == 4.0 && calculate_automatic_spline_degrees_of_freedom(1499.9) == 4.0 && calculate_automatic_spline_degrees_of_freedom(1500.0) == 6.0);

        const SplineFixture fixture{make_spline_fixture()};
        auto fit = [&](double spline_degrees_of_freedom, double interaction_degrees_of_freedom_multiplier, const std::string &term_type = "spline")
        {
            APLRRegressor model{spline_regressor()};
            model.term_type = term_type;
            model.spline_degrees_of_freedom = spline_degrees_of_freedom;
            model.interaction_degrees_of_freedom_multiplier = interaction_degrees_of_freedom_multiplier;
            model.fit(fixture.x, fixture.response, VectorXd(0), {}, fixture.folds);
            return model;
        };
        APLRRegressor automatic{fit(0.0, 2.0)};
        check("automatic degrees of freedom are used", automatic.spline_degrees_of_freedom_used == 4.0 && automatic.interaction_degrees_of_freedom_used == 8.0);
        check("the parameters are not changed by training", automatic.spline_degrees_of_freedom == 0.0 && automatic.interaction_degrees_of_freedom_multiplier == 2.0);
        check("automatic degrees of freedom give the same model as specifying them", approximately_equal_matrix(automatic.predict(fixture.x), fit(4.0, 2.0).predict(fixture.x), 0.0));
        const APLRRegressor specified{fit(5.0, 1.5)};
        check("interactions follow the degrees of freedom of main effects", specified.spline_degrees_of_freedom_used == 5.0 && specified.interaction_degrees_of_freedom_used == 7.5);
        APLRRegressor both{spline_regressor()};
        both.spline_degrees_of_freedom = 4.0;
        both.interaction_degrees_of_freedom = 8.0;
        both.interaction_degrees_of_freedom_multiplier = 5.0;
        both.fit(fixture.x, fixture.response, VectorXd(0), {}, fixture.folds);
        check("the multiplier is not used when the degrees of freedom of interactions are specified", both.interaction_degrees_of_freedom_used == 8.0 && approximately_equal_matrix(both.predict(fixture.x), automatic.predict(fixture.x), 0.0));
        check("interactions have at least one degree of freedom", fit(2.0, 0.1).interaction_degrees_of_freedom_used == 1.0);
        const APLRRegressor copy{automatic};
        check("used degrees of freedom are copied", copy.spline_degrees_of_freedom_used == 4.0 && copy.interaction_degrees_of_freedom_used == 8.0);
        check("no degrees of freedom without splines", std::isnan(fit(0.0, 2.0, "aplr").spline_degrees_of_freedom_used));

        // All logit models get the same, although the categories have different sizes
        const size_t rows{700}; // The smallest category alone would give fewer degrees of freedom
        MatrixXd x(rows, 1);
        std::vector<std::string> labels(rows);
        for (size_t i = 0; i < rows; ++i)
        {
            x(i, 0) = static_cast<double>(i * 7919 % rows) / rows;
            labels[i] = i % 15 == 0 ? "c" : (i % 2 == 0 ? "a" : "b");
        }
        APLRClassifier classifier;
        classifier.term_type = "spline";
        classifier.m = 2;
        classifier.n_jobs = 1;
        classifier.fit(x, labels);
        bool all_are_equal{true};
        for (const std::string &category : {"a", "b", "c"})
        {
            const APLRRegressor logit_model{classifier.get_logit_model(category)};
            all_are_equal = all_are_equal && logit_model.spline_degrees_of_freedom_used == 4.0 && logit_model.interaction_degrees_of_freedom_used == 8.0;
        }
        check("all logit models have the same automatic degrees of freedom", all_are_equal);
    }

    void spline_classification()
    {
        const SplineFixture fixture{make_spline_fixture()};
        APLRClassifier model;
        model.term_type = "spline";
        model.m = 300;
        model.n_jobs = 1;
        model.fit(fixture.x, fixture.labels, VectorXd(0), {}, fixture.folds);
        const auto predictions = model.predict(fixture.x);
        size_t correct{0};
        for (size_t row = 0; row < predictions.size(); ++row)
            correct += predictions[row] == fixture.labels[row];
        check("spline classifier fits the data", correct > 380);
        APLRRegressor logit_model{model.get_logit_model("high")};
        bool has_splines{false};
        for (auto &term : logit_model.terms)
            has_splines = has_splines || term.spline;
        check("logit model has splines", has_splines && logit_model.term_type == "spline");
        APLRClassifier copied(model);
        check("copies of spline classifiers are identical", approximately_equal_matrix(copied.predict_class_probabilities(fixture.x), model.predict_class_probabilities(fixture.x), 0.0));
    }

    void interactions_without_main_effects()
    {
        const SplineFixture fixture{make_spline_fixture()};
        for (const std::string term_type : {"aplr", "spline"})
        {
            auto fit = [&](APLRRegressor &model, const std::vector<std::vector<size_t>> &interactions, const std::vector<std::vector<size_t>> &interaction_constraints = {})
            { model.fit(fixture.x, fixture.response, VectorXd(0), {}, fixture.folds, {}, {}, VectorXi(0), interaction_constraints, MatrixXd(0, 0), {}, {}, {}, {}, interactions); };
            APLRRegressor model{spline_regressor()};
            model.term_type = term_type;
            fit(model, {{2, 1}});
            const auto used_predictors = get_used_predictors(model);
            check("excluded main effects are not used, " + term_type, used_predictors.count({1}) == 0 && used_predictors.count({2}) == 0);
            check("interaction without main effects is used, " + term_type, used_predictors.count({1, 2}) == 1 && used_predictors.count({0}) == 1);
            check("model with excluded main effects fits the data, " + term_type, calculate_relative_error(fixture.response, model.predict(fixture.x)) < 0.05);
            for (const std::vector<size_t> &invalid : {std::vector<size_t>{}, {1}, {1, 1}, {0, 4}})
                check("invalid interaction without main effects is rejected, " + term_type, throws([&]
                                                                                                   { fit(model, {invalid}); }));
            check("interaction that constraints do not allow is rejected, " + term_type, throws([&]
                                                                                                { fit(model, {{0, 1}}, {{0, 2}}); }));
            model.max_interaction_level = 0;
            check("interactions without main effects need interactions, " + term_type, throws([&]
                                                                                              { fit(model, {{0, 1}}); }));
        }
    }

    // Changes in 10.28.0
    void training_does_not_depend_on_levels()
    {
        SplineFixture fixture{make_spline_fixture()};
        const VectorXd weights{(fixture.x.col(1).array() + 1.5).matrix()};
        MatrixXi one_fold{fixture.folds.col(0)};
        double weight_sum{0.0}, weighted_sum{0.0};
        std::vector<double> training_response;
        for (Index row = 0; row < 400; ++row)
            if (one_fold(row, 0) == 1)
            {
                weight_sum += weights[row];
                weighted_sum += weights[row] * fixture.response[row];
                training_response.push_back(fixture.response[row]);
            }
        std::sort(training_response.begin(), training_response.end());
        for (const std::string loss : {"mse", "mae", "quantile"})
        {
            APLRRegressor model;
            model.m = 1;
            model.v = 1e-9; // So that the first boosting step has practically no effect
            model.n_jobs = 1;
            model.loss_function = loss;
            model.quantile = 0.8;
            model.fit(fixture.x, fixture.response, loss == "mse" ? weights : VectorXd(0), {}, one_fold);
            const double level{model.predict(fixture.x, false).mean()};
            const size_t position{loss == "mae" ? size_t{100} : size_t{160}};
            check("training starts from a suitable level, " + loss,
                  loss == "mse" ? std::fabs(level - weighted_sum / weight_sum) < 1e-6 : (level >= training_response[position - 2] - 1e-6 && level <= training_response[position + 1] + 1e-6));
        }

        fixture.x = (fixture.x.array() * 1024.0).round() / 1024.0; // So that numbers are not rounded when adding a constant
        APLRRegressor model;
        model.m = 100;
        model.n_jobs = 1;
        model.max_interaction_level = 0; // The values of interactions depend on the levels of predictors
        model.fit(fixture.x, fixture.response, VectorXd(0), {}, fixture.folds);
        MatrixXd moved{fixture.x};
        moved.leftCols(3).array() += 4096.0;
        APLRRegressor moved_model;
        moved_model.m = 100;
        moved_model.n_jobs = 1;
        moved_model.max_interaction_level = 0;
        moved_model.fit(moved, fixture.response, VectorXd(0), {}, fixture.folds);
        // Exact equality cannot be expected, because of rounding errors
        check("predictors far from zero are as easy to use", std::fabs(moved_model.get_cv_error() / model.get_cv_error() - 1.0) < 0.1);
    }

    // Changes in 10.29.0
    void capping_and_validation_of_input()
    {
        const SplineFixture fixture{make_spline_fixture()};
        check("default number of boosting steps", APLRRegressor().m == 10000 && APLRClassifier().m == 10000);
        for (const std::string term_type : {"aplr", "spline"})
        {
            APLRRegressor model{spline_regressor()};
            model.term_type = term_type;
            model.fit(fixture.x, fixture.response, VectorXd(0), {}, fixture.folds);
            const MatrixXd in_training{model.calculate_terms(fixture.x)};
            MatrixXd extreme{fixture.x};
            extreme.leftCols(3) *= 5.0;
            const MatrixXd capped{model.calculate_terms(extreme)};
            const MatrixXd not_capped{model.calculate_terms(extreme, false)};
            const ArrayXd lowest{in_training.colwise().minCoeff().transpose()}, highest{in_training.colwise().maxCoeff().transpose()};
            check("terms do not extrapolate, " + term_type, (capped.colwise().minCoeff().transpose().array() >= lowest - 1e-9).all() && (capped.colwise().maxCoeff().transpose().array() <= highest + 1e-9).all());
            check("terms can extrapolate, " + term_type, (not_capped.colwise().maxCoeff().transpose().array() > highest + 1e-3).any());
            check("capping has no effect on training data, " + term_type, approximately_equal_matrix(in_training, model.calculate_terms(fixture.x, false), 1e-9));
            check("too few names are rejected, " + term_type, throws([&]
                                                                     { model.set_term_names({"a"}); }));

            model.time_limit = std::numeric_limits<double>::infinity();
            const VectorXd predictions{model.predict(fixture.x)};
            model.fit(fixture.x, fixture.response, VectorXd(0), {}, fixture.folds);
            check("infinite time limit has no effect, " + term_type, approximately_equal_matrix(model.predict(fixture.x), predictions, 0.0));
            check("only zero weights are rejected, " + term_type, throws([&]
                                                                         { model.fit(fixture.x, fixture.response, VectorXd::Zero(400)); }));
            model.preprocess = false;
            check("invalid interaction constraint is rejected, " + term_type, throws([&]
                                                                                     { model.fit(fixture.x, fixture.response, VectorXd(0), {}, fixture.folds, {}, {}, VectorXi(0), {{0, 4}}); }));
        }

        // Terms have no limits during training and in models that were saved by versions before 10.29.0
        Term without_limits(0);
        check("terms without limits are not capped", std::isnan(without_limits.min_value_in_training) && approximately_equal_matrix(without_limits.calculate(fixture.x, true), fixture.x.col(0), 0.0));
        without_limits.max_value_in_training = 0.5;
        check("terms can have only one limit", approximately_equal_matrix(without_limits.calculate(fixture.x, true), fixture.x.col(0).cwiseMin(0.5), 0.0));

        VectorXi group(400);
        VectorXd weights{VectorXd::Ones(400)};
        for (Index row = 0; row < 400; ++row)
        {
            group[row] = static_cast<int>(row / 2 % 5);
            if (group[row] == 3)
                weights[row] = 0.0;
        }
        for (const std::string loss : {"group_mse", "group_mse_cycle"})
        {
            APLRRegressor model;
            model.m = 100;
            model.n_jobs = 1;
            model.loss_function = loss;
            model.validation_tuning_metric = loss == "group_mse_cycle" ? "mse" : "default";
            model.fit(fixture.x, fixture.response, weights, {}, fixture.folds, {}, {}, group);
            check("group without weight can be used with " + loss, model.terms.size() > 0 && std::isfinite(model.get_cv_error()));
        }
        APLRRegressor zero_bins;
        zero_bins.m = 20;
        zero_bins.n_jobs = 1;
        zero_bins.validation_tuning_metric = "group_mse_by_prediction";
        zero_bins.group_mse_by_prediction_bins = 0;
        zero_bins.fit(fixture.x, fixture.response);
        check("zero bins in tuning metric does not fail", !matrix_has_nan_or_infinite_elements(zero_bins.predict(fixture.x)));

        const VectorXd positive_response{fixture.response.array().exp()};
        const std::vector<std::tuple<std::string, std::string, double>> cases{std::make_tuple("mse", "log", 1.5), std::make_tuple("tweedie", "log", 2.5), std::make_tuple("gamma", "identity", 1.5), std::make_tuple("negative_binomial", "log", 0.5), std::make_tuple("exponential_power", "identity", 0.9)};
        for (auto &loss : cases)
        {
            APLRRegressor model;
            model.m = 200;
            model.n_jobs = 1;
            model.loss_function = std::get<0>(loss);
            model.link_function = std::get<1>(loss);
            model.dispersion_parameter = std::get<2>(loss);
            model.fit(fixture.x, positive_response, VectorXd(0), {}, fixture.folds);
            check("training does not diverge with " + model.loss_function + " and " + model.link_function, model.terms.size() > 0 && calculate_relative_error(positive_response, model.predict(fixture.x)) < 0.9);
        }

        // Custom functions get the response on its original scale when the link is log
        double highest_response{0.0};
        APLRRegressor custom;
        custom.m = 20;
        custom.n_jobs = 1;
        custom.loss_function = "custom_function";
        custom.link_function = "log";
        custom.calculate_custom_loss_function = calculate_custom_loss;
        custom.calculate_custom_hessian_function = calculate_custom_hessian;
        custom.calculate_custom_negative_gradient_function = [&](const VectorXd &y, const VectorXd &predictions, const VectorXi &, const MatrixXd &)
        {
            highest_response = std::max(highest_response, y.maxCoeff());
            return VectorXd(y - predictions);
        };
        custom.fit(fixture.x, 100.0 * positive_response, VectorXd(0), {}, fixture.folds);
        check("custom functions get the original response", std::fabs(highest_response / (100.0 * positive_response.maxCoeff()) - 1.0) < 1e-9);
    }

    // Arguments to the classifier refer to the original columns, also when preprocessing adds columns
    void classifier_arguments_with_preprocessing()
    {
        const SplineFixture fixture{make_spline_fixture()};
        std::vector<double> with_missing, signal;
        std::vector<std::string> category;
        for (Index row = 0; row < 400; ++row)
        {
            with_missing.push_back(row % 9 == 0 ? std::numeric_limits<double>::quiet_NaN() : fixture.x(row, 1));
            category.push_back(fixture.x(row, 3) > 0.0 ? "u" : "v");
            signal.push_back(fixture.x(row, 0));
        }
        CppDataFrame frame;
        frame.add_column("missing", std::move(with_missing));
        frame.add_column("category", std::move(category));
        frame.add_column("signal", std::move(signal));
        for (const std::string term_type : {"aplr", "spline"})
        {
            APLRClassifier model;
            model.term_type = term_type;
            model.m = 100;
            model.n_jobs = 1;
            model.fit(frame, fixture.labels, VectorXd(0), {}, fixture.folds, {}, {}, {{0}, {1}, {2}}, {0.0, 0.0, 0.5});
            APLRRegressor logit_model{model.get_logit_model("high")};
            bool only_uses_signal{logit_model.terms.size() > 0};
            for (auto &affiliation : logit_model.get_term_affiliations())
                only_uses_signal = only_uses_signal && affiliation == "signal";
            check("classifier arguments refer to the original columns, " + term_type, only_uses_signal);
            const MatrixXd probabilities{model.predict_class_probabilities(frame)};
            const size_t column{model.get_categories()[0] == "high" ? size_t{0} : size_t{1}};
            check("logit model accepts the same data as the classifier, " + term_type, approximately_equal_matrix(logit_model.predict(frame), probabilities.col(column), 1e-9));
            APLRRegressor other_model{model.get_logit_model("low")};
            check("logit models are consistent for two categories, " + term_type, approximately_equal_matrix((logit_model.get_cv_validation_predictions(0) + other_model.get_cv_validation_predictions(0)), VectorXd::Ones(logit_model.get_cv_y(0).size()), 1e-9) && approximately_equal_matrix(logit_model.get_cv_y(0) + other_model.get_cv_y(0), VectorXd::Ones(logit_model.get_cv_y(0).size())));
        }
    }

public:
    int run()
    {
        test("dataframe and preprocessor", [this]
             { dataframe_and_preprocessor(); });
        test("imputer encoder and utilities", [this]
             { imputer_encoder_and_utilities(); });
        test("dataframe edge cases", [this]
             { dataframe_edge_cases(); });
        test("utility functions", [this]
             { utility_functions(); });
        test("thread pool and term details", [this]
             { thread_pool_and_term_details(); });
        test("regressor fit and outputs", [this]
             { regressor_fit_and_outputs(); });
        test("regressor losses and callbacks", [this]
             { regressor_losses_and_callbacks(); });
        test("remaining model modes and copying", [this]
             { remaining_model_modes_and_copying(); });
        test("dataframe overloads and preprocessing", [this]
             { dataframe_overloads_and_preprocessing(); });
        test("classifier outputs", [this]
             { classifier_outputs(); });
        test("multiclass and regressor configuration", [this]
             { multiclass_and_regressor_configuration(); });
        test("parallel and hyperparameter configuration", [this]
             { parallel_and_hyperparameter_configuration(); });
        test("cv and term behavior", [this]
             { cv_and_term_behavior(); });
        test("ridge bins and interactions", [this]
             { ridge_bins_and_interactions(); });
        test("split point search finds the best term", [this]
             { split_point_search_finds_the_best_term(); });
        test("training cache does not influence estimates", [this]
             { training_cache_does_not_influence_estimates(); });
        test("validation and edge cases", [this]
             { validation_and_edge_cases(); });
        test("time limit", [this]
             { time_limit_behavior(); });
        test("memory safety", [this]
             { memory_safety(); });
        test("spline scales and bins", [this]
             { spline_scales_and_bins(); });
        test("smoothing spline solver", [this]
             { smoothing_spline_solver(); });
        test("tensor spline solver", [this]
             { tensor_spline_solver(); });
        test("spline regression", [this]
             { spline_regression(); });
        test("spline options", [this]
             { spline_options(); });
        test("automatic degrees of freedom", [this]
             { automatic_degrees_of_freedom(); });
        test("spline classification", [this]
             { spline_classification(); });
        test("interactions without main effects", [this]
             { interactions_without_main_effects(); });
        test("training does not depend on levels", [this]
             { training_does_not_depend_on_levels(); });
        test("capping and validation of input", [this]
             { capping_and_validation_of_input(); });
        test("classifier arguments with preprocessing", [this]
             { classifier_arguments_with_preprocessing(); });
        std::cout << "Passed " << passed << " checks; failed " << failed << " checks.\n";
        return failed == 0 ? 0 : 1;
    }
};

int main()
{
    return Tests{}.run();
}

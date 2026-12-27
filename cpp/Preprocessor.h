#pragma once

#include <vector>
#include <string>
#include <map>
#include <variant>
#include <stdexcept>
#include "../dependencies/eigen-3.4.0/Eigen/Dense"
#include "MedianImputer.h"
#include "OneHotEncoder.h"
#include "CppDataFrame.h"

class Preprocessor
{
public:
    Preprocessor() : is_fitted_(false) {}

    void fit(const CppDataFrame &df, const Eigen::VectorXd &sample_weight)
    {
        reset();
        original_column_names_ = df.get_column_names_in_order();
        for (const auto &col_name : original_column_names_)
        {
            if (df.is_numeric_column(col_name))
            {
                numeric_cols_.push_back(col_name);
            }
            else
            {
                categorical_cols_.push_back(col_name);
            }
        }

        if (df.empty())
        {
            return; // Nothing to fit
        }

        const std::vector<double> weights{get_weights(sample_weight, df.get_num_rows())};

        // Fit MedianImputer for numeric columns
        for (const auto &col_name : numeric_cols_)
        {
            const auto &col_data = df.get_numeric_column(col_name);
            numeric_imputers_[col_name].fit(col_data, weights);
        }

        // Fit OneHotEncoder for categorical columns
        for (const auto &col_name : categorical_cols_)
        {
            const auto &col_data = df.get_string_column(col_name);
            one_hot_encoders_[col_name].fit(col_data);
        }

        define_final_column_names();
        is_fitted_ = true;
    }

    // Equivalent to creating a CppDataFrame from X and using that, but without copying X
    void fit(const Eigen::MatrixXd &X, const Eigen::VectorXd &sample_weight, const std::vector<std::string> &X_names = {})
    {
        reset();
        const std::vector<std::pair<std::string, Eigen::Index>> columns{get_unique_columns(X, X_names)};
        for (const auto &column : columns)
        {
            original_column_names_.push_back(column.first);
            numeric_cols_.push_back(column.first);
        }
        if (columns.empty())
        {
            return; // Nothing to fit
        }

        const std::vector<double> weights{get_weights(sample_weight, static_cast<size_t>(X.rows()))};
        for (const auto &column : columns)
            numeric_imputers_[column.first].fit(X.col(column.second).data(), static_cast<size_t>(X.rows()), weights);

        define_final_column_names();
        is_fitted_ = true;
    }

    std::pair<Eigen::MatrixXd, std::vector<std::string>> transform(const CppDataFrame &df) const
    {
        if (!is_fitted_)
        {
            return df.to_matrix();
        }

        if (df.empty())
        {
            return {Eigen::MatrixXd(0, final_column_names_.size()), final_column_names_};
        }

        const size_t num_rows{df.get_num_rows()};
        Eigen::MatrixXd result_matrix(num_rows, final_column_names_.size());
        Eigen::Index current_col_offset{0};

        for (const auto &col_name : numeric_cols_)
        {
            const auto &col_data = df.get_numeric_column(col_name);
            transform_numeric_column(col_name, col_data.data(), result_matrix, current_col_offset);
        }

        for (const auto &col_name : categorical_cols_)
        {
            auto encoder_it = one_hot_encoders_.find(col_name);
            if (encoder_it == one_hot_encoders_.end())
                throw std::runtime_error("No fitted encoder for categorical column '" + col_name + "'.");

            const auto &col_data = df.get_string_column(col_name);
            const Eigen::Index num_categories{static_cast<Eigen::Index>(encoder_it->second.get_categories().size())};
            throw_error_if_columns_do_not_fit(result_matrix, current_col_offset, num_categories);
            if (num_rows > 0 && num_categories > 0)
            {
                result_matrix.middleCols(current_col_offset, num_categories).setZero();
                encoder_it->second.transform(col_data, result_matrix.col(current_col_offset).data());
            }
            current_col_offset += num_categories;
        }
        return {std::move(result_matrix), final_column_names_};
    }

    // Equivalent to creating a CppDataFrame from X and using that, but without copying X more than necessary
    std::pair<Eigen::MatrixXd, std::vector<std::string>> transform(const Eigen::MatrixXd &X, const std::vector<std::string> &X_names = {}) const
    {
        if (!is_fitted_)
        {
            return {X, X_names};
        }
        const std::vector<std::pair<std::string, Eigen::Index>> columns{get_unique_columns(X, X_names.empty() ? original_column_names_ : X_names)};
        if (columns.empty())
        {
            return {Eigen::MatrixXd(0, final_column_names_.size()), final_column_names_};
        }

        std::map<std::string, Eigen::Index> column_indexes(columns.begin(), columns.end());
        auto find_column = [&](const std::string &col_name)
        {
            auto it = column_indexes.find(col_name);
            if (it == column_indexes.end())
                throw std::runtime_error("Column '" + col_name + "' not found.");
            return it->second;
        };
        for (const auto &col_name : categorical_cols_)
        {
            find_column(col_name);
            throw std::runtime_error("Column '" + col_name + "' is not a string column.");
        }

        Eigen::MatrixXd result_matrix(X.rows(), final_column_names_.size());
        Eigen::Index current_col_offset{0};
        for (const auto &col_name : numeric_cols_)
            transform_numeric_column(col_name, X.col(find_column(col_name)).data(), result_matrix, current_col_offset);
        return {std::move(result_matrix), final_column_names_};
    }

    // If true then calling transform is unnecessary
    bool transform_would_return_an_equal_matrix(const Eigen::MatrixXd &X, const std::vector<std::string> &X_names = {}) const
    {
        if (!is_fitted_)
            return true;
        const auto &names_to_use = X_names.empty() ? original_column_names_ : X_names;
        bool columns_are_unchanged{X.cols() > 0 && static_cast<size_t>(X.cols()) == final_column_names_.size() &&
                                   numeric_cols_ == final_column_names_ && names_to_use == final_column_names_};
        return columns_are_unchanged && !X.hasNaN();
    }

    std::pair<Eigen::MatrixXd, std::vector<std::string>> fit_transform(const CppDataFrame &df, const Eigen::VectorXd &sample_weight)
    {
        fit(df, sample_weight);
        return transform(df);
    }

    std::pair<Eigen::MatrixXd, std::vector<std::string>> fit_transform(const Eigen::MatrixXd &X, const Eigen::VectorXd &sample_weight, const std::vector<std::string> &X_names = {})
    {
        fit(X, sample_weight, X_names);
        return transform(X, X_names);
    }

    std::vector<std::string> get_original_column_names() const
    {
        return original_column_names_;
    }

    std::vector<std::string> get_transformed_column_names() const
    {
        return final_column_names_;
    }

    // The index in the original data of the column that each transformed column was created from
    std::vector<size_t> get_original_column_index_of_each_transformed_column() const
    {
        std::map<std::string, size_t> original_indexes;
        for (size_t i = 0; i < original_column_names_.size(); ++i)
            original_indexes[original_column_names_[i]] = i;
        std::vector<size_t> output;
        output.reserve(final_column_names_.size());
        for (const auto &col_name : numeric_cols_)
            output.insert(output.end(), numeric_imputers_.at(col_name).had_nans_in_fit() ? 2 : 1, original_indexes.at(col_name));
        for (const auto &col_name : categorical_cols_)
            output.insert(output.end(), one_hot_encoders_.at(col_name).get_categories().size(), original_indexes.at(col_name));
        return output;
    }

    bool is_fitted() const
    {
        return is_fitted_;
    }

public:
    std::map<std::string, MedianImputer<double>> numeric_imputers_;
    std::map<std::string, OneHotEncoder> one_hot_encoders_;
    std::vector<std::string> numeric_cols_;
    std::vector<std::string> categorical_cols_;
    std::vector<std::string> final_column_names_;
    std::vector<std::string> original_column_names_;
    bool is_fitted_;

private:
    // Removes everything that was learned in an earlier fit
    void reset()
    {
        numeric_imputers_.clear();
        one_hot_encoders_.clear();
        numeric_cols_.clear();
        categorical_cols_.clear();
        final_column_names_.clear();
        original_column_names_.clear();
        is_fitted_ = false;
    }

    static std::vector<double> get_weights(const Eigen::VectorXd &sample_weight, size_t num_rows)
    {
        if (sample_weight.size() == 0)
            return std::vector<double>(num_rows, 1.0);
        if (num_rows > 0 && static_cast<size_t>(sample_weight.size()) != num_rows)
            throw std::runtime_error("sample_weight must have the same number of rows as the data.");
        return std::vector<double>(sample_weight.data(), sample_weight.data() + sample_weight.size());
    }

    // Names and column indexes. If a name is used more than once then the last of those columns is used, as in CppDataFrame.
    static std::vector<std::pair<std::string, Eigen::Index>> get_unique_columns(const Eigen::MatrixXd &X, const std::vector<std::string> &X_names)
    {
        std::vector<std::pair<std::string, Eigen::Index>> output;
        if (X.cols() == 0)
            return output;
        if (!X_names.empty() && X_names.size() != static_cast<size_t>(X.cols()))
            throw std::runtime_error("The number of column names must match the number of columns in the matrix.");

        std::map<std::string, size_t> positions;
        for (Eigen::Index i = 0; i < X.cols(); ++i)
        {
            const std::string name{X_names.empty() ? "X" + std::to_string(i + 1) : X_names[i]};
            const auto position = positions.emplace(name, output.size());
            bool name_is_new{position.second};
            if (name_is_new)
                output.push_back({name, i});
            else
                output[position.first->second].second = i;
        }
        return output;
    }

    void define_final_column_names()
    {
        for (const auto &col_name : numeric_cols_)
        {
            final_column_names_.push_back(col_name);
            if (numeric_imputers_.at(col_name).had_nans_in_fit())
            {
                final_column_names_.push_back(col_name + "_is_missing");
            }
        }
        for (const auto &col_name : categorical_cols_)
        {
            for (const auto &category : one_hot_encoders_.at(col_name).get_categories())
            {
                final_column_names_.push_back(col_name + "_" + category);
            }
        }
    }

    static void throw_error_if_columns_do_not_fit(const Eigen::MatrixXd &output, Eigen::Index column_offset, Eigen::Index columns)
    {
        if (column_offset + columns > output.cols())
            throw std::runtime_error("The preprocessor is in an invalid state because its column names do not match its other content.");
    }

    void transform_numeric_column(const std::string &col_name, const double *data, Eigen::MatrixXd &output, Eigen::Index &column_offset) const
    {
        auto imputer_it = numeric_imputers_.find(col_name);
        if (imputer_it == numeric_imputers_.end())
            throw std::runtime_error("No fitted imputer for numeric column '" + col_name + "'.");
        const MedianImputer<double> &imputer{imputer_it->second};
        const Eigen::Index columns{imputer.had_nans_in_fit() ? 2 : 1};
        throw_error_if_columns_do_not_fit(output, column_offset, columns);
        if (output.rows() > 0)
        {
            double *is_missing{imputer.had_nans_in_fit() ? output.col(column_offset + 1).data() : nullptr};
            imputer.transform(data, static_cast<size_t>(output.rows()), output.col(column_offset).data(), is_missing);
        }
        column_offset += columns;
    }
};

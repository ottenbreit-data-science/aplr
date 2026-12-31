#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "../dependencies/eigen-3.4.0/Eigen/Dense"
#include "constants.h"

using namespace Eigen;

const double LONG_TAIL_THRESHOLD{4.0};
const Index LONG_TAIL_MIN_UNIQUE_VALUES{10};

// Splines are not flexible enough where most observations are if a predictor has very long tails. Such predictors are therefore transformed
// with the inverse hyperbolic sine, which is close to linear near the center and logarithmic in the tails.
struct SplineScale
{
    double center{0.0};
    double scale{0.0}; // Zero when the predictor is not transformed

    SplineScale() {}

    explicit SplineScale(const Ref<const VectorXd> &x)
    {
        VectorXd sorted{x};
        std::sort(sorted.data(), sorted.data() + sorted.size());
        Index unique_values{1};
        for (Index i = 1; i < sorted.size() && unique_values < LONG_TAIL_MIN_UNIQUE_VALUES; ++i)
            unique_values += sorted[i] != sorted[i - 1];
        if (unique_values < LONG_TAIL_MIN_UNIQUE_VALUES)
            return;
        auto quantile = [&](double level)
        {
            const double position{level * static_cast<double>(sorted.size() - 1)};
            const Index below{static_cast<Index>(position)};
            const Index above{std::min(below + 1, sorted.size() - 1)};
            return sorted[below] + (position - static_cast<double>(below)) * (sorted[above] - sorted[below]);
        };
        center = quantile(0.5);
        double spread{0.5 * (quantile(0.9) - quantile(0.1))};
        if (!(spread > 0.0))
            spread = (sorted.array() - center).abs().mean();
        const double longest_tail{std::max(sorted[sorted.size() - 1] - center, center - sorted[0])};
        if (longest_tail >= LONG_TAIL_THRESHOLD * spread)
            scale = spread;
    }

    double transform(double x) const { return scale > 0.0 ? std::asinh((x - center) / scale) : x; }

    double transform_back(double transformed) const { return scale > 0.0 ? center + scale * std::sinh(transformed) : transformed; }

    VectorXd transform(const Ref<const VectorXd> &x) const
    {
        return x.unaryExpr([this](double value)
                           { return transform(value); });
    }
};

// Positions of observations relative to the knots of a natural cubic spline. The value of a spline for an observation is
// value_left * values[i] + value_right * values[i + 1] + curvature_left * d2[i] + curvature_right * d2[i + 1], where i is the interval and
// d2 contains the second derivatives at the knots. Natural cubic splines are linear outside of the knots.
struct SplinePositions
{
    std::vector<int> interval;
    VectorXd value_left, value_right, curvature_left, curvature_right;

    SplinePositions() {}

    SplinePositions(const VectorXd &knots, const Ref<const VectorXd> &x, bool cap, double lowest, double highest, const SplineScale &scale = SplineScale())
    {
        const Index rows{x.size()};
        const Index last_knot{knots.size() - 1};
        interval.resize(rows);
        value_left.resize(rows);
        value_right.resize(rows);
        curvature_left.resize(rows);
        curvature_right.resize(rows);
        for (Index row = 0; row < rows; ++row)
        {
            const double value{scale.transform(cap ? std::min(std::max(x[row], lowest), highest) : x[row])};
            const Index above{static_cast<Index>(std::upper_bound(knots.data(), knots.data() + knots.size(), value) - knots.data())};
            const Index i{std::min(std::max<Index>(above - 1, 0), last_knot - 1)};
            const double h{knots[i + 1] - knots[i]};
            interval[row] = static_cast<int>(i);
            if (value < knots[0])
            {
                const double distance{value - knots[0]};
                value_left[row] = 1.0 - distance / h;
                value_right[row] = distance / h;
                curvature_left[row] = -distance * h / 3.0;
                curvature_right[row] = -distance * h / 6.0;
            }
            else if (value > knots[last_knot])
            {
                const double distance{value - knots[last_knot]};
                value_left[row] = -distance / h;
                value_right[row] = 1.0 + distance / h;
                curvature_left[row] = distance * h / 6.0;
                curvature_right[row] = distance * h / 3.0;
            }
            else
            {
                const double a{(knots[i + 1] - value) / h};
                const double b{1.0 - a};
                value_left[row] = a;
                value_right[row] = b;
                curvature_left[row] = (a * a * a - a) * h * h / 6.0;
                curvature_right[row] = (b * b * b - b) * h * h / 6.0;
            }
        }
    }
};

// A natural cubic spline of one predictor, or a tensor product of natural cubic splines of two predictors
struct Spline
{
    VectorXd knots;       // After transforming the predictor
    VectorXd other_knots; // Empty when there is only one predictor
    SplineScale scale, other_scale;
    double min_value{0.0}, max_value{0.0}, other_min_value{0.0}, other_max_value{0.0}; // Ranges of the predictors in training
    // One row per knot and one column per other knot (one column if there is only one predictor)
    MatrixXd values;
    MatrixXd d2;            // Second derivatives with respect to the predictor
    MatrixXd other_d2;      // Second derivatives with respect to the other predictor
    MatrixXd d2_other_d2;

    bool is_interaction() const { return other_knots.size() > 0; }

    VectorXd calculate(const SplinePositions &positions) const
    {
        const Index rows{static_cast<Index>(positions.interval.size())};
        VectorXd output(rows);
        const double *f{values.data()};
        const double *s{d2.data()};
        for (Index row = 0; row < rows; ++row)
        {
            const int i{positions.interval[row]};
            output[row] = positions.value_left[row] * f[i] + positions.value_right[row] * f[i + 1] +
                          positions.curvature_left[row] * s[i] + positions.curvature_right[row] * s[i + 1];
        }
        return output;
    }

    VectorXd calculate(const SplinePositions &positions, const SplinePositions &other_positions) const
    {
        const Index rows{static_cast<Index>(positions.interval.size())};
        VectorXd output(rows);
        for (Index row = 0; row < rows; ++row)
        {
            const int i{positions.interval[row]};
            const int j{other_positions.interval[row]};
            auto along_predictor = [&](const MatrixXd &v, const MatrixXd &c, int column)
            {
                return positions.value_left[row] * v(i, column) + positions.value_right[row] * v(i + 1, column) +
                       positions.curvature_left[row] * c(i, column) + positions.curvature_right[row] * c(i + 1, column);
            };
            output[row] = other_positions.value_left[row] * along_predictor(values, d2, j) +
                          other_positions.value_right[row] * along_predictor(values, d2, j + 1) +
                          other_positions.curvature_left[row] * along_predictor(other_d2, d2_other_d2, j) +
                          other_positions.curvature_right[row] * along_predictor(other_d2, d2_other_d2, j + 1);
        }
        return output;
    }

    VectorXd calculate(const Ref<const VectorXd> &x, bool cap) const
    {
        return calculate(SplinePositions(knots, x, cap, min_value, max_value, scale));
    }

    VectorXd calculate(const Ref<const VectorXd> &x, const Ref<const VectorXd> &other_x, bool cap) const
    {
        return calculate(SplinePositions(knots, x, cap, min_value, max_value, scale),
                         SplinePositions(other_knots, other_x, cap, other_min_value, other_max_value, other_scale));
    }

    // One row per polynomial piece. For each predictor there are five columns: the lowest and highest predictor value, the center and scale of
    // the transformation (see SplineScale) and an origin. These are followed by the coefficients of the powers 0 to 3 of the transformed
    // predictor minus the origin. For interactions the coefficients are for all products of powers, where those of the other predictor
    // change first. Predictor values outside of the range in training are not covered.
    MatrixXd calculate_pieces() const
    {
        const std::vector<Piece> pieces{find_pieces(knots, scale, min_value, max_value)};
        if (!is_interaction())
        {
            MatrixXd output(pieces.size(), 9);
            for (size_t row = 0; row < pieces.size(); ++row)
            {
                const Index i{pieces[row].interval};
                const Vector4d at_knots{values(i, 0), values(i + 1, 0), d2(i, 0), d2(i + 1, 0)};
                output.row(row) << pieces[row].position, (pieces[row].to_coefficients * at_knots).transpose();
            }
            return output;
        }
        const std::vector<Piece> other_pieces{find_pieces(other_knots, other_scale, other_min_value, other_max_value)};
        MatrixXd output(pieces.size() * other_pieces.size(), 26);
        Index row{0};
        for (auto &piece : pieces)
            for (auto &other_piece : other_pieces)
            {
                const Index i{piece.interval}, j{other_piece.interval};
                Matrix4d at_knots;
                at_knots << values.block<2, 2>(i, j), other_d2.block<2, 2>(i, j), d2.block<2, 2>(i, j), d2_other_d2.block<2, 2>(i, j);
                const Matrix<double, 4, 4, RowMajor> coefficients{piece.to_coefficients * at_knots * other_piece.to_coefficients.transpose()};
                output.row(row++) << piece.position, other_piece.position, Map<const Matrix<double, 1, 16>>(coefficients.data());
            }
        return output;
    }

    void add_constant(double constant) { values.array() += constant; }

    void multiply_by(double factor)
    {
        values *= factor;
        d2 *= factor;
        other_d2 *= factor;
        d2_other_d2 *= factor;
    }

    // The other spline must have the same knots
    void add(const Spline &other)
    {
        values += other.values;
        d2 += other.d2;
        other_d2 += other.other_d2;
        d2_other_d2 += other.d2_other_d2;
    }

private:
    struct Piece
    {
        Index interval;
        Matrix<double, 1, 5> position;
        // Multiplied by the values at the two knots of the interval, followed by the second derivatives there, gives polynomial coefficients
        Matrix4d to_coefficients;
    };

    static std::vector<Piece> find_pieces(const VectorXd &knots, const SplineScale &scale, double lowest, double highest)
    {
        std::vector<Piece> output;
        const Index last_knot{knots.size() - 1};
        auto add_piece = [&](double from, double to, Index interval, Index origin, bool is_linear)
        {
            if (!(from < to))
                return;
            const double h{knots[interval + 1] - knots[interval]};
            const bool origin_is_to_the_left{origin == interval};
            Piece piece;
            piece.interval = interval;
            piece.position << from, to, scale.center, scale.scale, knots[origin];
            piece.to_coefficients.setZero();
            piece.to_coefficients(0, origin_is_to_the_left ? 0 : 1) = 1.0;
            if (origin_is_to_the_left)
                piece.to_coefficients.row(1) << -1.0 / h, 1.0 / h, -h / 3.0, -h / 6.0;
            else
                piece.to_coefficients.row(1) << -1.0 / h, 1.0 / h, h / 6.0, h / 3.0;
            if (!is_linear)
            {
                piece.to_coefficients(2, 2) = 0.5;
                piece.to_coefficients.row(3) << 0.0, 0.0, -1.0 / (6.0 * h), 1.0 / (6.0 * h);
            }
            output.push_back(piece);
        };
        std::vector<double> bounds;
        for (const double knot : knots)
            bounds.push_back(std::min(std::max(scale.transform_back(knot), lowest), highest));
        add_piece(lowest, bounds.front(), 0, 0, true);
        for (Index i = 0; i < last_knot; ++i)
            add_piece(bounds[i], bounds[i + 1], i, i, false);
        add_piece(bounds.back(), highest, last_knot - 1, last_knot, true);
        return output;
    }
};

// Observations are grouped by their predictor value. Each bin contains one unique value unless there are more than max_bins of them.
struct SplineBins
{
    std::vector<int> bin_of_row;
    VectorXd mean_value; // Weighted mean of the predictor in each bin, in increasing order
    double min_value{0.0}, max_value{0.0};

    Index size() const { return mean_value.size(); }

    SplineBins() {}

    SplineBins(const Ref<const VectorXd> &x, const VectorXd &sample_weight, size_t max_bins)
    {
        const size_t rows{static_cast<size_t>(x.size())};
        std::vector<int> order(rows);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b)
                  { return x[a] < x[b]; });
        min_value = x[order.front()];
        max_value = x[order.back()];
        size_t unique_values{1};
        for (size_t i = 1; i < rows; ++i)
            unique_values += x[order[i]] != x[order[i - 1]];
        const bool one_bin_per_unique_value{unique_values <= max_bins};
        const double rows_per_bin{static_cast<double>(rows) / static_cast<double>(max_bins)};

        bin_of_row.resize(rows);
        std::vector<double> weights(1, 0.0), means(1, 0.0);
        int bin{0};
        size_t rows_in_bin{0};
        for (size_t i = 0; i < rows; ++i)
        {
            const double value{x[order[i]]};
            const bool value_is_new{i > 0 && value != x[order[i - 1]]};
            if (value_is_new && (one_bin_per_unique_value || static_cast<double>(i) >= rows_per_bin * (bin + 1)))
            {
                weights.push_back(0.0);
                means.push_back(0.0);
                rows_in_bin = 0;
                ++bin;
            }
            bin_of_row[order[i]] = bin;
            ++rows_in_bin;
            const double w{sample_weight[order[i]]};
            weights[bin] += w;
            if (weights[bin] > 0.0)
                means[bin] += (value - means[bin]) * w / weights[bin];
            else // Only observations without weight so far
                means[bin] += (value - means[bin]) / static_cast<double>(rows_in_bin);
        }
        merge_bins_with_similar_values(weights, means);
        mean_value = Map<VectorXd>(means.data(), static_cast<Index>(means.size()));
    }

    // Very short distances between knots would cause numerical problems
    void merge_bins_with_similar_values(std::vector<double> &weights, std::vector<double> &means)
    {
        const double min_distance{1e-6 * (max_value - min_value)};
        std::vector<int> new_bins(means.size(), 0);
        size_t last{0};
        for (size_t i = 1; i < means.size(); ++i)
        {
            if (means[i] - means[last] > min_distance)
            {
                ++last;
                means[last] = means[i];
                weights[last] = weights[i];
            }
            else
            {
                const double weight{weights[last] + weights[i]};
                if (weight > 0.0)
                    means[last] += (means[i] - means[last]) * weights[i] / weight;
                weights[last] = weight;
            }
            new_bins[i] = static_cast<int>(last);
        }
        means.resize(last + 1);
        for (auto &bin : bin_of_row)
            bin = new_bins[bin];
    }
};

// Fits cubic smoothing splines with a knot at each x by using the algorithm of Reinsch. Computation time is linear in the number of knots.
class SmoothingSplineSolver
{
private:
    Index size;
    Index interior;
    double range;
    VectorXd h;                       // Distances between knots after scaling the predictor to a range of 1
    VectorXd r0, r1;                  // Diagonals of the matrix R
    VectorXd c0, c1, c2;              // Diagonals of Q'W^-1Q
    VectorXd d, l1, l2;               // Factorization of R + penalty * Q'W^-1Q

    double q_left(Index i) const { return 1.0 / h[i]; }
    double q_right(Index i) const { return 1.0 / h[i + 1]; }

public:
    VectorXd fitted;
    VectorXd second_derivatives; // For the unscaled predictor

    explicit SmoothingSplineSolver(const VectorXd &knots) : size{knots.size()}, interior{knots.size() - 2}, range{knots[knots.size() - 1] - knots[0]}
    {
        if (size < 3)
            throw std::runtime_error("At least three knots are needed for a smoothing spline.");
        h = (knots.tail(size - 1) - knots.head(size - 1)) / range;
        r0 = (h.head(interior) + h.tail(interior)) / 3.0;
        r1 = h.tail(interior) / 6.0; // The last value is not used
    }

    void factorize(const VectorXd &weights, double penalty)
    {
        c0.resize(interior);
        c1.setZero(interior);
        c2.setZero(interior);
        for (Index i = 0; i < interior; ++i)
        {
            const double left{q_left(i)}, right{q_right(i)}, middle{-left - right};
            c0[i] = left * left / weights[i] + middle * middle / weights[i + 1] + right * right / weights[i + 2];
            if (i + 1 < interior)
                c1[i] = middle * q_left(i + 1) / weights[i + 1] + right * (-q_left(i + 1) - q_right(i + 1)) / weights[i + 2];
            if (i + 2 < interior)
                c2[i] = right * q_left(i + 2) / weights[i + 2];
        }
        d.resize(interior);
        l1.setZero(interior);
        l2.setZero(interior);
        for (Index i = 0; i < interior; ++i)
        {
            double diagonal{r0[i] + penalty * c0[i]};
            double next{i + 1 < interior ? r1[i] + penalty * c1[i] : 0.0};
            if (i >= 1)
            {
                diagonal -= l1[i - 1] * l1[i - 1] * d[i - 1];
                next -= l1[i - 1] * l2[i - 1] * d[i - 1];
            }
            if (i >= 2)
                diagonal -= l2[i - 2] * l2[i - 2] * d[i - 2];
            d[i] = std::max(diagonal, std::numeric_limits<double>::min());
            l1[i] = next / d[i];
            l2[i] = penalty * c2[i] / d[i];
        }
    }

    // Call factorize first. The intercept is included.
    double calculate_degrees_of_freedom(double penalty) const
    {
        double trace{0.0};
        double b11{0.0}, b12{0.0}, b22{0.0}; // Central elements of the inverse, for rows i + 1 and i + 2
        for (Index i = interior - 1; i >= 0; --i)
        {
            const double b01{-l1[i] * b11 - l2[i] * b12};
            const double b02{-l1[i] * b12 - l2[i] * b22};
            const double b00{1.0 / d[i] - l1[i] * b01 - l2[i] * b02};
            trace += b00 * c0[i] + 2.0 * (b01 * c1[i] + b02 * c2[i]);
            b22 = b11;
            b12 = b01;
            b11 = b00;
        }
        return static_cast<double>(size) - penalty * trace;
    }

    // Call factorize first, with the same weights and penalty
    void solve(const VectorXd &response, const VectorXd &weights, double penalty)
    {
        VectorXd g(interior);
        for (Index i = 0; i < interior; ++i)
            g[i] = (response[i + 2] - response[i + 1]) / h[i + 1] - (response[i + 1] - response[i]) / h[i];
        for (Index i = 0; i < interior; ++i)
        {
            if (i >= 1)
                g[i] -= l1[i - 1] * g[i - 1];
            if (i >= 2)
                g[i] -= l2[i - 2] * g[i - 2];
        }
        g.array() /= d.array();
        for (Index i = interior - 1; i >= 0; --i)
        {
            if (i + 1 < interior)
                g[i] -= l1[i] * g[i + 1];
            if (i + 2 < interior)
                g[i] -= l2[i] * g[i + 2];
        }
        VectorXd q_times_g{VectorXd::Zero(size)};
        for (Index i = 0; i < interior; ++i)
        {
            q_times_g[i] += q_left(i) * g[i];
            q_times_g[i + 1] -= (q_left(i) + q_right(i)) * g[i];
            q_times_g[i + 2] += q_right(i) * g[i];
        }
        fitted = response - penalty * (q_times_g.array() / weights.array()).matrix();
        second_derivatives = VectorXd::Zero(size);
        second_derivatives.segment(1, interior) = g / (range * range);
    }
};

// Second derivatives at the knots of the natural cubic spline with the given values there
inline VectorXd calculate_second_derivatives(const VectorXd &knots, const VectorXd &values)
{
    const Index size{knots.size()};
    VectorXd output{VectorXd::Zero(size)};
    VectorXd upper(size);
    upper[0] = 0.0;
    for (Index i = 1; i < size - 1; ++i)
    {
        const double left{knots[i] - knots[i - 1]}, right{knots[i + 1] - knots[i]};
        const double pivot{(left + right) / 3.0 - left / 6.0 * upper[i - 1]};
        upper[i] = right / 6.0 / pivot;
        output[i] = ((values[i + 1] - values[i]) / right - (values[i] - values[i - 1]) / left - left / 6.0 * output[i - 1]) / pivot;
    }
    for (Index i = size - 2; i >= 1; --i)
        output[i] -= upper[i] * output[i + 1];
    return output;
}

// Finds the penalty for which a decreasing function returns the wanted degrees of freedom
template <typename Function>
double find_spline_penalty(double degrees_of_freedom, const Function &calculate_degrees_of_freedom)
{
    double low{-14.0}, high{12.0};
    for (int i = 0; i < 35; ++i)
    {
        const double middle{0.5 * (low + high)};
        if (calculate_degrees_of_freedom(std::pow(10.0, middle)) > degrees_of_freedom)
            low = middle;
        else
            high = middle;
    }
    return std::pow(10.0, 0.5 * (low + high));
}

// What is needed about one predictor for fitting tensor products. Does not depend on the response.
struct TensorMargin
{
    VectorXd bins; // The value that represents each bin
    VectorXd knots;
    MatrixXd second_derivative_operator; // Multiplied by the values at the knots gives the second derivatives there
    MatrixXd penalty;                    // Integral of the squared second derivative
    MatrixXd basis;                      // One row per bin and one column per knot
    // Multiplied by the values at the knots these give Bernstein coefficients in each interval, of the slope (scaled) and of the spline. A
    // polynomial is not negative in an interval if its Bernstein coefficients there are not negative. The bounds also include the values of
    // the spline at the ends of the range in training, because the first and last knots are slightly inside of it.
    MatrixXd slopes, bounds;

    TensorMargin() {}

    // For using main effects as tensor products
    static TensorMargin constant()
    {
        TensorMargin output;
        output.bins = output.knots = VectorXd::Zero(1);
        output.second_derivative_operator = output.penalty = MatrixXd::Zero(1, 1);
        output.basis = output.bounds = MatrixXd::Ones(1, 1);
        output.slopes = MatrixXd::Zero(0, 1);
        return output;
    }

    // Lowest and highest are the ends of the range in training, transformed as the bins
    TensorMargin(const VectorXd &bins, size_t max_knots, double lowest, double highest) : bins{bins}
    {
        choose_knots(std::max<size_t>(max_knots, 2));
        const Index k{knots.size()};
        second_derivative_operator = MatrixXd::Zero(k, k);
        penalty = MatrixXd::Zero(k, k);
        if (k >= 3)
        {
            const VectorXd h{knots.tail(k - 1) - knots.head(k - 1)};
            MatrixXd r{MatrixXd::Zero(k - 2, k - 2)};
            MatrixXd q_transposed{MatrixXd::Zero(k - 2, k)};
            for (Index i = 0; i < k - 2; ++i)
            {
                r(i, i) = (h[i] + h[i + 1]) / 3.0;
                if (i + 1 < k - 2)
                    r(i, i + 1) = r(i + 1, i) = h[i + 1] / 6.0;
                q_transposed(i, i) = 1.0 / h[i];
                q_transposed(i, i + 1) = -1.0 / h[i] - 1.0 / h[i + 1];
                q_transposed(i, i + 2) = 1.0 / h[i + 1];
            }
            second_derivative_operator.middleRows(1, k - 2) = r.ldlt().solve(q_transposed);
            penalty = q_transposed.transpose() * second_derivative_operator.middleRows(1, k - 2);
        }
        basis = MatrixXd(bins.size(), k);
        const SplinePositions positions(knots, bins, false, 0.0, 0.0);
        for (Index column = 0; column < k; ++column)
        {
            Spline cardinal;
            cardinal.values = VectorXd::Unit(k, column);
            cardinal.d2 = second_derivative_operator.col(column);
            basis.col(column) = cardinal.calculate(positions);
        }
        calculate_bernstein_coefficients(lowest, highest);
    }

private:
    void calculate_bernstein_coefficients(double lowest, double highest)
    {
        const Index k{knots.size()};
        slopes = MatrixXd(2 * (k - 1) + 1, k);
        bounds = MatrixXd(3 * (k - 1) + 3, k);
        const MatrixXd identity{MatrixXd::Identity(k, k)};
        for (Index i = 0; i < k - 1; ++i)
        {
            const double h{knots[i + 1] - knots[i]};
            const RowVectorXd secant{(identity.row(i + 1) - identity.row(i)) / h};
            const RowVectorXd d2_left{second_derivative_operator.row(i)}, d2_right{second_derivative_operator.row(i + 1)};
            const RowVectorXd slope_left{secant - h / 6.0 * (2.0 * d2_left + d2_right)};
            const RowVectorXd slope_right{secant + h / 6.0 * (d2_left + 2.0 * d2_right)};
            slopes.row(2 * i) = slope_left;
            slopes.row(2 * i + 1) = 3.0 * secant - slope_left - slope_right;
            slopes.row(2 * i + 2) = slope_right;
            bounds.row(3 * i) = identity.row(i);
            bounds.row(3 * i + 1) = identity.row(i) + h / 3.0 * slope_left;
            bounds.row(3 * i + 2) = identity.row(i + 1) - h / 3.0 * slope_right;
            bounds.row(3 * i + 3) = identity.row(i + 1);
        }
        // Splines are linear outside of the knots
        bounds.row(3 * k - 2) = identity.row(0) + std::min(lowest - knots[0], 0.0) * slopes.row(0);
        bounds.row(3 * k - 1) = identity.row(k - 1) + std::max(highest - knots[k - 1], 0.0) * slopes.row(2 * k - 2);
        slopes.rowwise().normalize();
    }

    // Knots are placed at quantiles, including the first and last bin
    void choose_knots(size_t max_knots)
    {
        const Index number_of_bins{bins.size()};
        if (number_of_bins <= static_cast<Index>(max_knots))
        {
            knots = bins;
            return;
        }
        const double last{bins[number_of_bins - 1]};
        const double min_distance{1e-3 * (last - bins[0])};
        std::vector<double> chosen;
        for (size_t i = 0; i + 1 < max_knots; ++i)
        {
            const double value{bins[static_cast<Index>(std::llround(static_cast<double>(i) * static_cast<double>(number_of_bins - 1) / static_cast<double>(max_knots - 1)))]};
            if (chosen.empty() || value - chosen.back() > min_distance)
                chosen.push_back(value);
        }
        while (chosen.size() > 1 && last - chosen.back() <= min_distance)
            chosen.pop_back();
        chosen.push_back(last);
        knots = Map<VectorXd>(chosen.data(), static_cast<Index>(chosen.size()));
    }
};

// The constraints that hold with equality in a monotonic fit. Kept between boosting steps because they usually change little.
struct ActiveConstraints
{
    Index size{0};
    MatrixXd normals;
    MatrixXd directions; // The normals multiplied by the inverse of the matrix in the least squares problem
    MatrixXd factor;     // Cholesky factor of the products of normals and directions

    void add(const VectorXd &normal, const VectorXd &direction, const VectorXd &new_row, double pivot)
    {
        if (normals.size() == 0)
        {
            normals = directions = MatrixXd(normal.size(), normal.size());
            factor = MatrixXd::Zero(normal.size(), normal.size());
        }
        normals.col(size) = normal;
        directions.col(size) = direction;
        factor.row(size).head(size) = new_row.transpose();
        factor(size, size) = pivot;
        ++size;
    }

    void drop(Index dropped)
    {
        --size;
        for (Index i = dropped; i < size; ++i)
        {
            normals.col(i) = normals.col(i + 1);
            directions.col(i) = directions.col(i + 1);
            factor.row(i).head(i + 2) = factor.row(i + 1).head(i + 2);
        }
        factor.row(size).setZero();
        for (Index i = dropped; i < size; ++i)
        {
            JacobiRotation<double> rotation;
            rotation.makeGivens(factor(i, i), factor(i, i + 1));
            factor.middleRows(i, size - i).applyOnTheRight(i, i + 1, rotation);
            factor(i, i + 1) = 0.0;
        }
    }

    VectorXd solve_lower(const VectorXd &x) const { return factor.topLeftCorner(size, size).triangularView<Lower>().solve(x); }

    VectorXd solve_upper(const VectorXd &x) const { return factor.topLeftCorner(size, size).triangularView<Lower>().transpose().solve(x); }
};

// Fits tensor product splines with fixed weights and degrees of freedom to different responses
class TensorSplineSolver
{
private:
    MatrixXd response_to_values;

public:
    bool is_valid{false};
    MatrixXd weights; // One row per bin of the first predictor and one column per bin of the second. Sums to one.

    TensorSplineSolver() {}

    TensorSplineSolver(const TensorMargin &first, const TensorMargin &second, const MatrixXd &unscaled_weights, double degrees_of_freedom, double weight_without_effect)
    {
        const double total_weight{unscaled_weights.sum()};
        if (!(total_weight > 0.0))
            return;
        weights = unscaled_weights / total_weight;
        const Index k1{first.knots.size()}, k2{second.knots.size()};
        MatrixXd gram{MatrixXd::Zero(k1 * k2, k1 * k2)};
        for (Index i = 0; i < weights.rows(); ++i)
        {
            if (!(weights.row(i).maxCoeff() > 0.0))
                continue;
            const MatrixXd gram_in_row{second.basis.transpose() * weights.row(i).asDiagonal() * second.basis};
            for (Index a = 0; a < k1; ++a)
            {
                const double value{first.basis(i, a)};
                if (value == 0.0)
                    continue;
                for (Index b = 0; b <= a; ++b)
                    gram.block(a * k2, b * k2, k2, k2) += value * first.basis(i, b) * gram_in_row;
            }
        }
        gram.triangularView<StrictlyUpper>() = gram.transpose();

        const MatrixXd gram1{first.basis.transpose() * weights.rowwise().sum().asDiagonal() * first.basis};
        const MatrixXd gram2{second.basis.transpose() * weights.colwise().sum().transpose().asDiagonal() * second.basis};
        // Both predictors are smoothed to a similar extent
        const double scale1{first.penalty.trace() > 0.0 ? gram1.trace() / first.penalty.trace() : 0.0};
        const double scale2{second.penalty.trace() > 0.0 ? gram2.trace() / second.penalty.trace() : 0.0};
        MatrixXd penalty(k1 * k2, k1 * k2);
        for (Index a = 0; a < k1; ++a)
            for (Index b = 0; b < k1; ++b)
                penalty.block(a * k2, b * k2, k2, k2) = scale1 * first.penalty(a, b) * gram2 + scale2 * gram1(a, b) * second.penalty;

        // Combinations of predictor values without observations are only determined by the penalty. This keeps the matrix invertible.
        gram += 1e-6 * penalty;
        // The penalty does not affect products of linear effects, so these could otherwise become extreme where there are few observations.
        // Works as if there also were observations without any effect at each combination of knots.
        gram.diagonal().array() += weight_without_effect;
        gram.diagonal().array() += 1e-7 * gram.trace() / static_cast<double>(k1 * k2);
        LLT<MatrixXd> cholesky(gram);
        if (cholesky.info() != Success)
            return;
        MatrixXd transformed{cholesky.matrixL().solve(penalty)};
        transformed = cholesky.matrixL().solve(transformed.transpose()).eval();
        SelfAdjointEigenSolver<MatrixXd> solver(transformed);
        if (solver.info() != Success)
            return;
        const ArrayXd eigenvalues{solver.eigenvalues().cwiseMax(0.0)};
        const double spline_penalty{find_spline_penalty(degrees_of_freedom + 1.0, [&](double value)
                                                        { return (1.0 / (1.0 + value * eigenvalues)).sum(); })};
        const MatrixXd to_values{cholesky.matrixU().solve(solver.eigenvectors())};
        response_to_values = to_values * (1.0 / (1.0 + spline_penalty * eigenvalues)).matrix().asDiagonal() * to_values.transpose();
        is_valid = response_to_values.allFinite();
    }

    // The response is the sum in each bin of the weight multiplied by the working response, divided by the total weight. Returns the values
    // at the knots, with one row per knot of the first predictor.
    MatrixXd fit(const TensorMargin &first, const TensorMargin &second, const MatrixXd &response) const
    {
        const Matrix<double, Dynamic, Dynamic, RowMajor> projected{first.basis.transpose() * response * second.basis};
        const VectorXd values{response_to_values * Map<const VectorXd>(projected.data(), projected.size())};
        return Map<const Matrix<double, Dynamic, Dynamic, RowMajor>>(values.data(), projected.rows(), projected.cols());
    }

    // Changes a fit so that current + fit is monotonic in each predictor that has a constraint (above 0 if increasing, below 0 if
    // decreasing), while increasing the penalized squared error that the fit minimizes as little as possible. Uses the dual active set method
    // of Goldfarb and Idnani, starting from the active constraints. The current values must already be monotonic.
    void make_monotonic(const TensorMargin &first, const TensorMargin &second, int constraint, int other_constraint, const MatrixXd &current, ActiveConstraints &active, MatrixXd &values) const
    {
        typedef Matrix<double, Dynamic, Dynamic, RowMajor> RowMajorMatrix;
        struct Constraints
        {
            const MatrixXd &left, &right;
            double sign;
        };
        std::vector<Constraints> constraints;
        if (constraint != 0)
            constraints.push_back({first.slopes, second.bounds, constraint > 0 ? 1.0 : -1.0});
        if (other_constraint != 0)
            constraints.push_back({first.bounds, second.slopes, other_constraint > 0 ? 1.0 : -1.0});

        const Index size{values.size()};
        const double tolerance{1e-10 * std::max(values.cwiseAbs().maxCoeff(), current.cwiseAbs().maxCoeff())};
        RowMajorMatrix total{current + values};
        Map<VectorXd> x(total.data(), size);
        VectorXd multipliers;
        while (active.size > 0)
        {
            multipliers = active.solve_upper(active.solve_lower(-(active.normals.leftCols(active.size).transpose() * x)));
            Index lowest;
            if (multipliers.minCoeff(&lowest) >= 0.0)
            {
                x += active.directions.leftCols(active.size) * multipliers;
                break;
            }
            active.drop(lowest);
        }
        if (active.size == 0)
            multipliers.resize(0);
        const Index max_iterations{20 * size + 100};
        VectorXd normal(size);
        double multiplier{0.0};
        bool find_new_constraint{true};
        bool is_solved{false};
        for (Index iteration = 0; iteration < max_iterations; ++iteration)
        {
            if (find_new_constraint)
            {
                double lowest{-tolerance};
                for (auto &c : constraints)
                {
                    Index i, j;
                    const MatrixXd slack{c.sign * (c.left * total * c.right.transpose())};
                    const double value{slack.minCoeff(&i, &j)};
                    if (!(value < lowest))
                        continue;
                    lowest = value;
                    const RowMajorMatrix product{c.sign * c.left.row(i).transpose() * c.right.row(j)};
                    normal = Map<const VectorXd>(product.data(), size);
                }
                if (lowest == -tolerance)
                {
                    is_solved = true;
                    break;
                }
                multiplier = 0.0;
            }
            const VectorXd full_direction{response_to_values * normal};
            VectorXd direction{full_direction};
            VectorXd new_row, changes;
            if (active.size > 0)
            {
                new_row = active.solve_lower(active.directions.leftCols(active.size).transpose() * normal);
                changes = active.solve_upper(new_row);
                direction.noalias() -= active.directions.leftCols(active.size) * changes;
            }
            const double slope{direction.dot(normal)};
            const bool can_move{active.size < size && slope > 1e-10 * full_direction.dot(normal)};
            double step{can_move ? std::max(-x.dot(normal) / slope, 0.0) : std::numeric_limits<double>::infinity()};
            Index dropped{-1};
            for (Index i = 0; i < active.size; ++i)
                if (changes[i] > 0.0 && multipliers[i] / changes[i] < step)
                {
                    step = multipliers[i] / changes[i];
                    dropped = i;
                }
            if (!std::isfinite(step))
                break;
            if (can_move)
                x += step * direction;
            multipliers -= step * changes;
            multiplier += step;
            find_new_constraint = dropped < 0;
            if (find_new_constraint)
            {
                active.add(normal, full_direction, new_row, std::sqrt(slope));
                multipliers.conservativeResize(active.size);
                multipliers[active.size - 1] = multiplier;
            }
            else
            {
                active.drop(dropped);
                const VectorXd remaining{multipliers.tail(active.size - dropped)};
                multipliers.conservativeResize(active.size);
                multipliers.tail(active.size - dropped) = remaining;
            }
        }
        if (!is_solved)
            active.size = 0; // Starts from scratch the next time

        // Removes what remains of violations, which are tiny unless the maximum number of iterations was reached, by adding linear effects
        auto find_missing_slope = [](const MatrixXd &slack, const VectorXd &slack_of_linear_effect)
        { return std::max((-slack.rowwise().minCoeff().array() / slack_of_linear_effect.array()).maxCoeff(), 0.0); };
        if (constraint != 0)
        {
            const Constraints &c{constraints.front()};
            const double missing{find_missing_slope(c.sign * (c.left * total * c.right.transpose()), first.slopes * first.knots)};
            total.colwise() += c.sign * missing * (first.knots.array() - first.knots.mean()).matrix();
        }
        if (other_constraint != 0)
        {
            const Constraints &c{constraints.back()};
            const double missing{find_missing_slope(c.sign * (c.left * total * c.right.transpose()).transpose(), second.slopes * second.knots)};
            total.rowwise() += c.sign * missing * (second.knots.array() - second.knots.mean()).matrix().transpose();
        }
        values = total - current;
    }
};

// Bins and knots of a predictor
struct SplinePredictor
{
    SplineScale scale;
    VectorXd knots; // One per bin, after transforming the predictor
    double min_value{0.0}, max_value{0.0};
    TensorMargin margin;
    VectorXd screening_bins;
    int monotonic_constraint{0};
    TensorMargin monotonic_margin; // For the main effect when there is a monotonic constraint. Has fewer knots, which makes fitting fast.

    bool can_be_used() const { return knots.size() >= 2; }

    const VectorXd &main_effect_knots() const { return monotonic_constraint != 0 ? monotonic_margin.knots : knots; }
};

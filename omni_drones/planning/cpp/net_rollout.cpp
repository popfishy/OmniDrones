#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>

using Vec = Eigen::Vector3d;
using Mat = Eigen::Matrix3d;
using Field = Eigen::Matrix<double, 3, 36>;
using Ends = Eigen::Matrix<double, 3, 4>;
using Eigen::Map;
using Eigen::MatrixXd;
using Eigen::VectorXd;
constexpr std::array<int, 4> corners{0, 5, 30, 35};
const Vec gravity(0, 0, -9.81);

struct Box {
    Vec center, velocity, spin, force, moment;
    Mat rotation;
    double depth;

    void contact(int first, int second, const Field &nodes, const Field &speeds, Field &forces,
                 std::array<bool,36> *shared) {
        const Vec origin = rotation.transpose() * (nodes.col(first) - center);
        const Vec span = rotation.transpose() * (nodes.col(second) - nodes.col(first));
        if ((origin.cwiseMin(origin + span).array() > .212).any() ||
            (origin.cwiseMax(origin + span).array() < -.212).any()) return;
        double bounds[8] = {0., 1.};
        int count = 2;
        for (int axis = 0; axis < 3; ++axis) {
            if (std::abs(span[axis]) < 1e-14) continue;
            for (double face : {-.2, .2}) {
                double time = (face - origin[axis]) / span[axis];
                if (time > 0. && time < 1.) bounds[count++] = time;
            }
        }
        std::sort(bounds, bounds + count);
        double best = 1., fraction = 0.;
        for (int interval = 1; interval < count; ++interval) {
            double lower = bounds[interval - 1], upper = bounds[interval];
            Vec point = origin + span * (.5 * (lower + upper));
            Vec face = point.cwiseMax(-.2).cwiseMin(.2);
            Vec slope = (point.array().abs() > .2).select(span, Vec::Zero());
            double time = std::clamp(slope.dot(face - origin) / std::max(1e-20, slope.squaredNorm()), lower, upper);
            auto test = [&](double candidate) {
                Vec excess = (origin + candidate * span).cwiseAbs().array() - .2;
                double distance = excess.cwiseMax(0.).norm() + std::min(0., excess.maxCoeff());
                if (distance < best) { best = distance; fraction = candidate; }
            };
            test(time);
            if (slope.isZero()) {
                test(upper);
                for (int axis = 0; axis < 3; ++axis) {
                    for (int other = axis + 1; other < 3; ++other) {
                        for (double sign : {-1., 1.}) {
                            double rate = span[axis] - sign * span[other];
                            if (std::abs(rate) > 1e-14)
                                test(std::clamp((sign * origin[other] - origin[axis]) / rate, lower, upper));
                        }
                    }
                }
            }
        }
        if (best >= .012) return;
        depth = std::max(depth, .012 - best);
        if (shared && (fraction <= 1e-6 || fraction >= 1. - 1e-6)) {
            auto &seen = (*shared)[fraction < .5 ? first : second];
            if (seen) return;
            seen = true;
        }
        Vec local = origin + fraction * span;
        Vec normal = local.cwiseMax(-.2).cwiseMin(.2) - local;
        if (normal.norm() < 1e-12) {
            int axis;
            local.cwiseAbs().maxCoeff(&axis);
            normal = -std::copysign(1., local[axis]) * Vec::Unit(axis);
        }
        normal = rotation * normal.normalized();
        Vec arm = rotation * local;
        Vec slip = (1. - fraction) * speeds.col(first) + fraction * speeds.col(second) - velocity - spin.cross(arm);
        double rate = normal.dot(slip);
        Vec tangent = slip - rate * normal;
        Vec load = std::clamp(110. * (.012 - best) + 2.2 * rate, 0., 6.) *
                   (normal + .55 * tangent / std::max(.12, tangent.norm()));
        force += load;
        moment += arm.cross(load);
        forces.col(first) -= (1. - fraction) * load;
        forces.col(second) -= fraction * load;
    }
};

extern "C" void predict(int ticks, int steps, int loaded, int driven, int rank, double stiffness, double damping,
                        double attachmentK, double attachmentC, double attachmentLimit, double payloadMass,
                        const double *modes, const double *projection, const double *initial, const double *inputs,
                        double *output) {
    double period = .008 / steps;
    Field nodes = Map<const Field>(initial), speeds = Map<const Field>(initial + 108);
    Ends tips = Map<const Ends>(initial + 216), rates = Map<const Ends>(initial + 228);
    Ends carriers = Map<const Ends>(initial + 240), velocities = Map<const Ends>(initial + 252);
    Ends acceleration = Map<const Ends>(initial + 264);
#ifdef INDI_RESPONSE
    Ends vertical, angular;
    const Vec hover = gravity * (1. + (.4 + payloadMass + .48) / 8.);
    for (int index = 0; index < 4; ++index) {
        Vec specific = acceleration.col(index) - hover;
        vertical.col(index) = specific.normalized();
        angular.col(index) = specific.cross(Map<const Vec>(initial + 289 + 3 * index)) / std::max(1., specific.squaredNorm());
    }
#endif
    Box box;
    box.center = Map<const Vec>(initial + 276);
    box.velocity = Map<const Vec>(initial + 279);
    box.rotation = Eigen::Quaterniond(initial[282], initial[283], initial[284], initial[285]).normalized().toRotationMatrix();
    box.spin = Map<const Vec>(initial + 286);
    Map<const MatrixXd> basis(modes, 108, rank), project(projection, rank, 108);
    if (rank) {
        Field momentum = .01 * speeds;
        for (int corner : corners) momentum.col(corner) *= 2.;
        Map<VectorXd>(speeds.data(), 108) = basis * (project * Map<VectorXd>(momentum.data(), 108));
    }
    for (int tick = 0; tick < ticks; ++tick, output += 20) {
        std::fill(output, output + 20, 0.);
        for (int step = 0; step < steps; ++step) {
            const double *input = inputs + (tick * steps + step) * 36;
            if (driven) {
                tips = Map<const Ends>(input);
                rates = Map<const Ends>(input + 12);
            }
            Field forces = Field::Zero();
            box.force.setZero();
            box.moment.setZero();
            box.depth = 0.;
            std::array<bool,36> shared{};
            for (int edge = 0; edge < 60; ++edge) {
                int first = edge < 30 ? edge + edge / 5 : edge - 30;
                int second = first + (edge < 30 ? 1 : 6);
                Vec delta = nodes.col(second) - nodes.col(first);
                double length = delta.norm();
                if (length > .25) {
                    Vec axis = delta / length;
                    Vec load = axis * std::max(0., stiffness * (length - .25) + damping * axis.dot(speeds.col(second) - speeds.col(first)));
                    forces.col(first) += load;
                    forces.col(second) -= load;
                }
                if (loaded) box.contact(first, second, nodes, speeds, forces, loaded == 2 ? &shared : nullptr);
            }
            if (loaded) {
                output[17] = std::max(output[17], box.depth);
                if (box.depth > .045) {
                    std::fill(output, output + 20 * (ticks - tick), 0.);
                    output[17] = box.depth;
                    return;
                }
                box.velocity += period * (gravity + box.force / payloadMass);
                box.center += period * box.velocity;
                box.spin += period * box.moment / (payloadMass * .4 * .4 / 6.);
                if (box.spin.norm() > 1e-12)
                    box.rotation = Eigen::AngleAxisd(period * box.spin.norm(), box.spin.normalized()) * box.rotation;
            }
            for (int index = 0; index < 4; ++index) {
                int corner = corners[index];
                Vec stretch = tips.col(index) - nodes.col(corner);
                Vec load = attachmentK * stretch + attachmentC * (rates.col(index) - speeds.col(corner));
                output[13 + index] = std::max(output[13 + index], stretch.norm());
                output[18] = std::max(output[18], load.norm());
                load /= std::max(1., load.norm() / attachmentLimit);
                output[9 + index] = load.norm();
                forces.col(corner) += load;
                if (!driven) {
                    Vec desired = Map<const Vec>(input + 3 * index);
                    Vec velocity = Map<const Vec>(input + 12 + 3 * index);
                    Vec command = Map<const Vec>(input + 24 + 3 * index);
                    Vec feedback = 5.1 * (desired - carriers.col(index)) + 4.7 * (velocity - velocities.col(index));
#ifdef INDI_RESPONSE
                    Vec sway = 7. * (nodes.col(corner) - carriers.col(index)) + 4. * (speeds.col(corner) - velocities.col(index)) + .2 * velocity;
                    feedback.head<2>() += sway.head<2>();
                    Vec requested = command + feedback - hover;
                    Vec current = vertical.col(index);
                    angular.col(index) += period * (90. * current.cross(requested.normalized()) - 30. * angular.col(index));
                    current = (current + period * angular.col(index).cross(current)).normalized();
                    vertical.col(index) = current;
                    double thrust = (acceleration.col(index) - hover).norm();
                    thrust += period / .014 * (current.dot(requested) - thrust);
                    acceleration.col(index) = hover + thrust * current;
#else
                    Vec sway = 6. * (nodes.col(corner) - carriers.col(index)) + 5. * (speeds.col(corner) - velocities.col(index)) + .2 * velocity;
                    feedback.head<2>() += sway.head<2>();
                    acceleration.col(index) += period / .19 * (command + feedback - acceleration.col(index));
                    acceleration(2,index) = command.z() + feedback.z();
#endif
                    Vec anchor = carriers.col(index) - Vec(0., 0., .06);
                    Vec axis = (tips.col(index) - anchor).normalized();
                    Vec relative = rates.col(index) - velocities.col(index);
                    Vec drive = 1.5 * (gravity - acceleration.col(index)) - 3. * load / .12 - .2 * relative;
                    Vec tangent = drive - drive.dot(axis) * axis;
                    velocities.col(index) += period * acceleration.col(index);
                    carriers.col(index) += period * velocities.col(index);
                    relative += period * tangent;
                    axis = (axis + period * relative / .915).normalized();
                    rates.col(index) = velocities.col(index) + relative - axis.dot(relative) * axis;
                    tips.col(index) = carriers.col(index) - Vec(0., 0., .06) + .915 * axis;
                }
            }
            Field change;
            if (rank) {
                for (int node = 0; node < 36; ++node) forces.col(node) += .01 * gravity;
                for (int corner : corners) forces.col(corner) += .01 * gravity;
                Map<VectorXd>(change.data(), 108) = basis * (project * Map<VectorXd>(forces.data(), 108));
            } else {
                for (int corner : corners) forces.col(corner) *= .5;
                change = (100. * forces).colwise() + gravity;
            }
            speeds += period * change;
            nodes += period * speeds;
        }
        Vec center = nodes.rowwise().mean();
        Map<Vec> position(output);
        position = center;
        if (loaded) Map<Vec>(output + 3) = box.center - center;
        Vec normal = (nodes.col(30) - nodes.col(5)).cross(nodes.col(35) - nodes.col(0)).normalized();
        Map<Vec>(output + 6) = normal.z() < 0. ? -normal : normal;
        output[19] = box.force.z();
    }
}

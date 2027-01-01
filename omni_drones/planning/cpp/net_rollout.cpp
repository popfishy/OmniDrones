#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <limits>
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
    std::array<Vec, 60> entry;
    Vec half = Vec::Constant(.2);
    Vec inverseInertia = Vec::Zero();
    double period = 0., inverseMass = 0.;
    bool sphere = false, upward = false;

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


constexpr double mergeSigma = .006, activationDepth = .0015;

struct ContactItem {
    bool active = false;
    double fraction = 0., activation = 0., depth = 0.;
    Vec arm = Vec::Zero();
    Vec tangent = Vec::Zero(), normal = Vec::Zero();
    double magnitude = 0.;
};

static double facePatch(const Vec &origin, const Vec &span, const Vec &half, double fraction,
                        const Vec &normal, double depth) {
    int axis;
    double alignment = normal.cwiseAbs().maxCoeff(&axis);
    if (alignment <= .99 || depth <= 0.) return fraction;
    double begin = 0., end = 1.;
    for (int dim = 0; dim < 3; ++dim) {
        if (dim == axis) continue;
        if (std::abs(span[dim]) < 1.e-12) {
            if (std::abs(origin[dim]) > half[dim]) return fraction;
            continue;
        }
        double lower = (-half[dim]-origin[dim])/span[dim], upper = (half[dim]-origin[dim])/span[dim];
        begin = std::max(begin, std::min(lower,upper));
        end = std::min(end, std::max(lower,upper));
    }
    if (end <= begin) return fraction;
    double spread = (end-begin)*std::abs(span[axis]);
    double flat = std::max(0., 1.-spread/std::clamp(depth,1.e-9,activationDepth));
    double blend = flat*flat*(3.-2.*flat)*std::min(1.,(alignment-.99)/.01);
    return fraction + blend*(.5*(begin+end)-fraction);
}

static double closestBox(const Vec &origin, const Vec &span, const Vec &half, double &fraction) {
    std::array<double, 8> knots{0., 1.};
    for (int axis = 0; axis < 3; ++axis) {
        double divisor = span[axis] == 0. ? 1. : span[axis];
        knots[2 + 2 * axis] = std::clamp((-half[axis] - origin[axis]) / divisor, 0., 1.);
        knots[3 + 2 * axis] = std::clamp((half[axis] - origin[axis]) / divisor, 0., 1.);
    }
    std::sort(knots.begin(), knots.end());
    double best = 1e18;
    auto test = [&](double candidate) {
        Vec excess = (origin + candidate * span).cwiseAbs() - half;
        double distance = excess.cwiseMax(0.).norm() + std::min(0., excess.maxCoeff());
        if (distance < best) {
            best = distance;
            fraction = candidate;
        }
    };
    for (double time : knots) test(time);
    for (int index = 1; index < 8; ++index) {
        double lower = knots[index - 1], upper = knots[index];
        if (lower == upper) continue;
        Vec point = origin + span * (.5 * (lower + upper));
        Vec nearest = point.cwiseMax(-half).cwiseMin(half);
        Vec slope = (point.cwiseAbs().array() > half.array()).select(span, Vec::Zero());
        if (slope.squaredNorm() > 1e-20)
            test(std::clamp(slope.dot(nearest - origin) / slope.squaredNorm(), lower, upper));
    }
    if (best > 0.) return best;
    for (double side : {1., -1.}) {
        for (double sign : {1., -1.}) {
            for (int axis = 0; axis < 3; ++axis) {
                for (int other = axis + 1; other < 3; ++other) {
                    double rate = span[axis] - sign * span[other];
                    double offset = sign * origin[other] - origin[axis] + side * (half[axis] - half[other]);
                    if (std::abs(rate) > 1e-20) test(std::clamp(offset / rate, 0., 1.));
                }
            }
        }
    }
    for (int axis = 0; axis < 3; ++axis)
        if (std::abs(span[axis]) > 1e-20) test(std::clamp(-origin[axis] / span[axis], 0., 1.));
    return best;
}

static ContactItem measureSmooth(Box &box, int edge, int first, int second, const Field &nodes, const Field &speeds) {
    ContactItem item;
    Vec origin = box.rotation.transpose() * (nodes.col(first) - box.center);
    Vec span = box.rotation.transpose() * (nodes.col(second) - nodes.col(first));
    span = (span.array().abs() < 1.e-14).select(Vec::Zero(), span);
    Vec extent = box.half.array() + .012;
    Vec &entry = box.entry[edge];
    if ((origin.cwiseMin(origin + span).array() > extent.array()).any() ||
        (origin.cwiseMax(origin + span).array() < -extent.array()).any()) {
        entry.setZero();
        return item;
    }
    double fraction = 0., bestSd;
    if (box.sphere) {
        fraction = std::clamp(-origin.dot(span) / std::max(1e-20, span.squaredNorm()), 0., 1.);
        bestSd = (origin + fraction * span).norm() - box.half[0];
    } else {
        bestSd = closestBox(origin, span, box.half, fraction);
    }
    item.depth = std::max(0., .012 - bestSd);
    if (bestSd >= .012) {
        entry.setZero();
        return item;
    }
    Vec point = origin + span * fraction;
    Vec normal;
    if (box.sphere) {
        entry.setZero();
        normal = -box.rotation * point / std::max(point.norm(), 1e-12);
    } else {
        if (bestSd >= 0. || entry.isZero(0.)) {
            Vec diff = point - point.cwiseMax(-box.half).cwiseMin(box.half);
            if (diff.norm() > 1e-12) {
                entry = diff.normalized();
            } else {
                Vec excess = point.cwiseAbs() - box.half;
                double threshold = excess.maxCoeff() - 1e-7;
                int axis = excess[0] >= threshold ? 0 : (excess[1] >= threshold ? 1 : 2);
                entry = (point[axis] < 0. ? -1. : 1.) * Vec::Unit(axis);
            }
        }
        normal = -box.rotation * entry;
        if (bestSd >= 0.) fraction = facePatch(origin,span,box.half,fraction,entry,item.depth);
        point = origin+span*fraction;
    }
    Vec arm = box.rotation * point;
    Vec slip = (1. - fraction) * speeds.col(first) + fraction * speeds.col(second) - box.velocity - box.spin.cross(arm);
    double rate = normal.dot(slip);
    Vec tangent = slip - rate * normal;
    double phase = std::clamp((.012 - bestSd) / activationDepth, 0., 1.);
    double activation = phase * phase * (3. - 2. * phase);
    double magnitude = std::clamp(110. * (.012 - bestSd) + 2.2 * activation * rate, 0., 6.);
    if (activation > 1e-3 && magnitude > 0. && normal.z() > .2 && arm.z() < 0.) box.upward = true;
    item.active = true;
    item.fraction = fraction;
    item.activation = activation;
    item.arm = arm;
    item.normal = normal;
    item.tangent = tangent;
    item.magnitude = magnitude;
    return item;
}

static void accumulateItem(Box &box, const ContactItem &item, double weight, Field &forces, int first, int second) {
    double magnitude = weight*item.magnitude;
    double drag = magnitude*.55/std::max(.12,item.tangent.norm());
    if (box.period > 0.) {
        auto inverse = [](int node) { return node == 0 || node == 5 || node == 30 || node == 35 ? 50. : 100.; };
        Vec lever = box.rotation.transpose()*item.arm.cross(item.tangent/std::max(1.e-9,item.tangent.norm()));
        double mobility = box.inverseMass+box.inverseInertia.dot(lever.cwiseAbs2())
            + (1.-item.fraction)*(1.-item.fraction)*inverse(first)+item.fraction*item.fraction*inverse(second);
        drag = std::min(drag,1./(box.period*mobility));
    }
    Vec load = magnitude*item.normal+drag*item.tangent;
    box.force += load;
    box.moment += item.arm.cross(load);
    forces.col(first) -= (1. - item.fraction) * load;
    forces.col(second) -= item.fraction * load;
}

static void contactBoxSmooth(Box &box, const Field &nodes, const Field &speeds, Field &forces) {
    std::array<ContactItem,60> contacts;
    for (int edge = 0; edge < 60; ++edge) {
        int first = edge < 30 ? edge + edge / 5 : edge - 30;
        int second = first + (edge < 30 ? 1 : 6);
        contacts[edge] = measureSmooth(box, edge, first, second, nodes, speeds);
        box.depth = std::max(box.depth, contacts[edge].depth);
    }
    for (int i = 0; i < 60; ++i) {
        if (!contacts[i].active || contacts[i].activation <= 0.) continue;
        double sum = 0.;
        for (int j = 0; j < 60; ++j) {
            if (!contacts[j].active || contacts[j].activation <= 0.) continue;
            double distance2 = (contacts[i].arm - contacts[j].arm).squaredNorm();
            sum += std::exp(-distance2 / (2. * mergeSigma * mergeSigma)) * contacts[j].activation;
        }
        double weight = contacts[i].activation / std::max(1., sum);
        int first = i < 30 ? i + i / 5 : i - 30;
        int second = first + (i < 30 ? 1 : 6);
        accumulateItem(box, contacts[i], weight, forces, first, second);
    }
}

extern "C" void contact_step(const double *center, const double *rotation, const double *velocity, const double *spin,
                                const double *nodes, const double *speeds, double *force, double *moment,
                                double *reaction, double *depthOut, const double *geometry, double *memory,
                                double period, double mass) {
    Box box;
    box.center = Map<const Vec>(center);
    box.velocity = Map<const Vec>(velocity);
    box.spin = Map<const Vec>(spin);
    box.force.setZero(); box.moment.setZero(); box.depth = 0.;
    box.half = Map<const Vec>(geometry);
    box.sphere = geometry[3] != 0.;
    if (period>0.) {
        box.period = period;
        box.inverseMass = 1./mass;
        Vec inertia = mass/3.*(Vec::Constant(box.half.squaredNorm())-box.half.cwiseAbs2());
        if (box.sphere) inertia.setConstant(.4*mass*box.half[0]*box.half[0]);
        box.inverseInertia = inertia.cwiseInverse();
    }
    for (int edge = 0; edge < 60; ++edge) box.entry[edge] = Map<const Vec>(memory + 3 * edge);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) box.rotation(r, c) = rotation[3 * r + c];
    Field nodeField, speedField, forces = Field::Zero();
    for (int i = 0; i < 36; ++i)
        for (int c = 0; c < 3; ++c) { nodeField(c, i) = nodes[3 * i + c]; speedField(c, i) = speeds[3 * i + c]; }
    contactBoxSmooth(box, nodeField, speedField, forces);
    for (int edge = 0; edge < 60; ++edge) Map<Vec>(memory + 3 * edge) = box.entry[edge];
    for (int c = 0; c < 3; ++c) { force[c] = box.force[c]; moment[c] = box.moment[c]; }
    for (int i = 0; i < 36; ++i)
        for (int c = 0; c < 3; ++c) reaction[3 * i + c] = forces(c, i);
    *depthOut = box.depth;
}

extern "C" void contact_payload(const double *center, const double *rotation, const double *velocity, const double *spin,
                                const double *nodes, const double *speeds, double *force, double *moment,
                                double *reaction, double *depthOut, const double *geometry, double *memory) {
    contact_step(center,rotation,velocity,spin,nodes,speeds,force,moment,reaction,depthOut,geometry,memory,0.,0.);
}

extern "C" void contact_box(const double *center, const double *rotation, const double *velocity, const double *spin,
                            const double *nodes, const double *speeds, double *force, double *moment,
                            double *reaction, double *depthOut) {
    double geometry[] = {.2, .2, .2, 0.}, memory[180]{};
    contact_payload(center, rotation, velocity, spin, nodes, speeds, force, moment, reaction, depthOut, geometry, memory);
}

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
    for (auto &value : box.entry) value.setZero();
    const bool pickup = loaded == 5 || loaded == 6;
    bool released = !pickup;
    const bool detailed = loaded == 4 || pickup;
    const int width = pickup ? 25 : detailed ? 21 : 20;
    if (detailed) {
        for (int edge = 0; edge < 60; ++edge) box.entry[edge] = Map<const Vec>(initial + 301 + 3 * edge);
        box.half = Map<const Vec>(initial + 481);
        box.sphere = initial[484] != 0.;
    }
    Vec inertia = payloadMass / 3. * (Vec::Constant(box.half.squaredNorm()) - box.half.cwiseAbs2());
    if (box.sphere) inertia.setConstant(.4 * payloadMass * box.half[0] * box.half[0]);
    if (detailed && payloadMass>0.) {
        box.period = period;
        box.inverseMass = 1./payloadMass;
        box.inverseInertia = inertia.cwiseInverse();
    }
    Map<const MatrixXd> basis(modes, 108, rank), project(projection, rank, 108);
    if (rank) {
        Field momentum = .01 * speeds;
        for (int corner : corners) momentum.col(corner) *= 2.;
        Map<VectorXd>(speeds.data(), 108) = basis * (project * Map<VectorXd>(momentum.data(), 108));
    }
    for (int tick = 0; tick < ticks; ++tick, output += width) {
        std::fill(output, output + width, 0.);
        if (detailed) {
            output[19] = std::numeric_limits<double>::max();
            output[20] = 1.;
        }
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
            box.upward = false;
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
                if (loaded >= 3) continue;
                if (loaded) box.contact(first, second, nodes, speeds, forces, loaded == 2 ? &shared : nullptr);
            }
            if (pickup && !released) {
                Field reaction = Field::Zero();
                contactBoxSmooth(box, nodes, speeds, reaction);
                if (box.force.norm() >= .04) {
                    released = true;
                    forces += reaction;
                    output[21] = speeds.rowwise().mean().norm();
                    output[22] = step + 1;
                }
            } else if (loaded >= 3) contactBoxSmooth(box, nodes, speeds, forces);
            if (pickup) {
                output[23] = std::max(output[23], box.force.norm());
                output[24] = std::max(output[24], (box.velocity-speeds.rowwise().mean()).norm());
            }
            if (pickup && !released) {
                if (loaded == 6) box.velocity.z() += period * initial[485];
                box.center += period * box.velocity;
            }
            if (loaded && released) {
                if (detailed) {
                    output[19] = std::min(output[19], box.force.z());
                    if (!box.upward || box.force.z() < .1) output[20] = 0.;
                }
                output[17] = std::max(output[17], box.depth);
                if (box.depth > .045) {
                    std::fill(output, output + width * (ticks - tick), 0.);
                    output[17] = box.depth;
                    return;
                }
                box.velocity += period * (gravity + box.force / payloadMass);
                box.center += period * box.velocity;
                Vec angularMomentum = box.rotation * inertia.cwiseProduct(box.rotation.transpose() * box.spin);
                angularMomentum += period * box.moment;
                box.spin = box.rotation * (box.rotation.transpose() * angularMomentum).cwiseQuotient(inertia);
                if (box.spin.norm() > 1e-12)
                    box.rotation = Eigen::AngleAxisd(period * box.spin.norm(), box.spin.normalized()) * box.rotation;
                box.spin = box.rotation * (box.rotation.transpose() * angularMomentum).cwiseQuotient(inertia);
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
        if (!detailed) output[19] = box.force.z();
    }
}

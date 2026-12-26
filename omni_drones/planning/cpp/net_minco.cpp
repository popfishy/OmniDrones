#include <gcopter/maneuver.hpp>
#include <gcopter/minco.hpp>
#include <iomanip>

using Eigen::MatrixXd;
using Eigen::VectorXd;

int main(int argc, char **argv) {
    std::cout << std::setprecision(17);
    if (argc == 2 && std::string(argv[1]) == "circle") {
        int pieces;
        Eigen::Matrix3Xd points, velocity, acceleration;
        Eigen::VectorXi speeds, accelerations;
        Eigen::Vector3d offset(-.2, .5, 0.);
        gcopter::traj_small_circle(pieces, points, velocity, acceleration, speeds, accelerations, offset, 3.2);
        MatrixXd result = MatrixXd::Zero(pieces + 1, 9);
        result.row(0).head<3>() << -3.2, .5, 3.2;
        result.row(pieces) = result.row(0);
        result.block(1, 0, pieces - 1, 3) = points.transpose();
        for (int index = 0; index < speeds.size(); ++index)
            result.row(speeds(index)+1).segment<3>(3) = velocity.col(index).transpose();
        for (int index = 0; index < accelerations.size(); ++index)
            result.row(accelerations(index)+1).tail<3>() = acceleration.col(index).transpose();
        std::cout << result << std::endl;
        return 0;
    }
    int pieces;
    while (std::cin >> pieces) {
        if (pieces < 2 || pieces > 256) return 2;
        VectorXd times(pieces);
        for (int index = 0; index < pieces; ++index)
            if (!(std::cin >> times(index)) || !(times(index) > .01)) return 3;
        MatrixXd knots(3*(pieces+1), 15);
        for (int row = 0; row < knots.rows(); ++row)
            for (int col = 0; col < knots.cols(); ++col)
                if (!(std::cin >> knots(row,col))) return 4;
        MatrixXd head = MatrixXd::Zero(4,15), tail = head;
        head.topRows(3) = knots.topRows(3);
        tail.topRows(3) = knots.bottomRows(3);
        minco::MINCO_S4NU curve;
        curve.setConditions(head.leftCols(3).transpose(), tail.leftCols(3).transpose(),
                            head.rightCols(12), tail.rightCols(12), Eigen::Vector3d::Zero(),
                            Eigen::Vector3d::Zero(), {}, {}, {}, pieces, 4, 1.);
        int inner = pieces - 1;
        MatrixXd values(inner,45);
        for (int index = 0; index < inner; ++index)
            for (int order = 0; order < 3; ++order)
                values.row(index).segment(15*order,15) = knots.row(3*(index+1)+order);
        auto force = [&](int index) { return Eigen::Map<VectorXd>(values.col(index+3).data(),12*inner); };
        curve.setParameters(values.leftCols(3),force(0),values.middleCols(15,3),force(15),
                            values.middleCols(30,3),force(30),{},{},times);
        const auto &coeff = curve.getCoeffs();
        if (!coeff.allFinite()) return 5;
        std::cout << coeff << std::endl;
        int backward;
        if (!(std::cin >> backward)) break;
        if (!backward) continue;
        VectorXd partial(coeff.size()), timeGrad, forceGrad, grad = VectorXd::Zero(45*inner);
        for (int index = 0; index < partial.size(); ++index) if (!(std::cin >> partial(index))) return 6;
        Eigen::MatrixX3d pointGrad;
        curve.propogateGrad(partial,VectorXd::Zero(pieces),pointGrad,forceGrad,timeGrad,grad,3*inner,12*inner,0);
        grad.head(3*inner) = Eigen::Map<VectorXd>(pointGrad.data(),3*inner);
        grad.segment(3*inner,12*inner) = forceGrad;
        std::cout << timeGrad.transpose() << '\n' << Eigen::Map<MatrixXd>(grad.data(),inner,45) << std::endl;
    }
}

#include "commons.h"
bool esti_plane(PointVec &points, const double &thresh, V4D &out)
{
    const size_t n = points.size();
    if (n < 3)
        return false;
    V3D normvec;
    if (n == 5)
    {
        Eigen::Matrix<double, 5, 3> A;
        const Eigen::Matrix<double, 5, 1> b = Eigen::Matrix<double, 5, 1>::Constant(-1.0);
        for (size_t i = 0; i < 5; i++)
        {
            A(i, 0) = points[i].x;
            A(i, 1) = points[i].y;
            A(i, 2) = points[i].z;
        }
        normvec = A.colPivHouseholderQr().solve(b);
    }
    else
    {
        Eigen::MatrixXd A(n, 3);
        const Eigen::MatrixXd b = Eigen::MatrixXd::Constant(n, 1, -1.0);
        for (size_t i = 0; i < n; i++)
        {
            A(i, 0) = points[i].x;
            A(i, 1) = points[i].y;
            A(i, 2) = points[i].z;
        }
        normvec = A.colPivHouseholderQr().solve(b);
    }
    double norm = normvec.norm();
    out[0] = normvec(0) / norm;
    out[1] = normvec(1) / norm;
    out[2] = normvec(2) / norm;
    out[3] = 1.0 / norm;
    for (size_t j = 0; j < n; j++)
    {
        if (std::fabs(out(0) * points[j].x + out(1) * points[j].y + out(2) * points[j].z + out(3)) > thresh)
        {
            return false;
        }
    }
    return true;
}

float sq_dist(const PointType &p1, const PointType &p2)
{
    return (p1.x - p2.x) * (p1.x - p2.x) + (p1.y - p2.y) * (p1.y - p2.y) + (p1.z - p2.z) * (p1.z - p2.z);
}
#include "commons.h"
#include <Eigen/Eigenvalues>
#include <cmath>

bool esti_plane(PointVec &points, const double &thresh, V4D &out)
{
    const size_t n = points.size();
    if (n < 3)
        return false;

    V3D centroid = V3D::Zero();
    for (size_t i = 0; i < n; i++)
    {
        centroid(0) += points[i].x;
        centroid(1) += points[i].y;
        centroid(2) += points[i].z;
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    centroid *= inv_n;

    M3D cov = M3D::Zero();
    for (size_t i = 0; i < n; i++)
    {
        const V3D d(points[i].x - centroid(0),
                    points[i].y - centroid(1),
                    points[i].z - centroid(2));
        cov.noalias() += d * d.transpose();
    }
    cov *= inv_n;

    Eigen::SelfAdjointEigenSolver<M3D> solver;
    solver.computeDirect(cov);
    const V3D evals = solver.eigenvalues();
    if (!evals.allFinite() || evals(2) < 1e-6)
        return false;
    // Reject degenerate 1D collinear neighborhoods (e.g. all neighbors on a single LiDAR ring).
    if (evals(1) < 1e-4 || evals(1) < 1e-3 * evals(2))
        return false;

    const V3D normal = solver.eigenvectors().col(0);
    const double d = -normal.dot(centroid);
    out[0] = normal(0);
    out[1] = normal(1);
    out[2] = normal(2);
    out[3] = d;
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
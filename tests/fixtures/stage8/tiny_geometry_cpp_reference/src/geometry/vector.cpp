#include "geometry/vector.hpp"

#include <cmath>
#include <cstdio>

namespace geometry {
namespace vector {

Vec2::Vec2(double x_, double y_) : x(x_), y(y_) {}

Vec2 Vec2::operator+(const Vec2& other) const { return Vec2(x + other.x, y + other.y); }
Vec2 Vec2::operator-(const Vec2& other) const { return Vec2(x - other.x, y - other.y); }
Vec2 Vec2::scale(double factor) const { return Vec2(x * factor, y * factor); }
double Vec2::dot(const Vec2& other) const { return x * other.x + y * other.y; }
double Vec2::cross(const Vec2& other) const { return x * other.y - y * other.x; }
double Vec2::norm() const { return std::hypot(x, y); }

std::string Vec2::repr() const {
    char buf[96];
    std::snprintf(buf, sizeof buf, "Vec2(%g, %g)", x, y);
    return buf;
}

const Vec2 ORIGIN(0.0, 0.0);

}  // namespace vector
}  // namespace geometry

#include "geometry/vector.hpp"
#include <cmath>
#include <string>

namespace geometry {
namespace vector {

Vec2::Vec2(float x, float y) : x(x), y(y) {}

Vec2 Vec2::operator+(const Vec2& other) const {
    return Vec2(x + other.x, y + other.y);
}

Vec2 Vec2::operator-(const Vec2& other) const {
    return Vec2(x - other.x, y - other.y);
}

Vec2 Vec2::scale(float factor) const {
    return Vec2(x * factor, y * factor);
}

float Vec2::dot(const Vec2& other) const {
    return x * other.x + y * other.y;
}

float Vec2::cross(const Vec::Vec2& other) const {
    return x * other.y - y * other.x;
}

float Vec2::norm() const {
    return std::hypot(x, y);
}

std::string Vec2::toString() const {
    return "Vec2(" + std::to_string(x) + ", " + std::to_string(y) + ")";
}

const Vec2 Vec2::ORIGIN = Vec2(0.0f, 0.0f);

} // namespace vector
} // namespace geometry

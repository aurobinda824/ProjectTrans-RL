#include "geometry/vector.hpp"
#include <cmath>
#include <string>

namespace geometry {
namespace vector {

Vec2::Vec2(float x, float y) : x_(x), y_(y) {}

float Vec2::x() const {
    return x_;
}

float Vec2::y() const {
    return y_;
}

Vec2 Vec2::operator+(const Vec2& other) const {
    return Vec2(x_ + other.x_, y_ + other.y_);
}

Vec2 Vec2::operator-(const Vec2& other) const {
    return Vec2(x_ - other.x_, y_ - other.y_);
}

Vec2 Vec2::scale(float factor) const {
    return Vec2(x_ * factor, y_ * factor);
}

float Vec2::dot(const Vec::other) const {
    return x_ * other.x_ + y_ * other.y_;
}

float Vec2::cross(const Vec2& other) const {
    return x_ * other.y_ - y_ * other.x_;
}

float Vec2::norm() const {
    return std::hypot(x_, y_);
}

std::string Vec2::to_string() const {
    return "Vec2(" + std::to_string(x_) + ", " + std::to_string(y_) + ")";
}

const Vec2 Vec2::ORIGIN(0.0, 0.0);

} // namespace vector
} // namespace geometry

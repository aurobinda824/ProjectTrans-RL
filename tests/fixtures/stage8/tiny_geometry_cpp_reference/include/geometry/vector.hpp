#pragma once

#include <string>

namespace geometry {
namespace vector {

// Immutable 2-D vector with double components (Python float).
struct Vec2 {
    double x;
    double y;

    Vec2(double x_, double y_);

    Vec2 operator+(const Vec2& other) const;
    Vec2 operator-(const Vec2& other) const;
    Vec2 scale(double factor) const;
    double dot(const Vec2& other) const;
    double cross(const Vec2& other) const;
    double norm() const;
    std::string repr() const;
};

extern const Vec2 ORIGIN;

}  // namespace vector
}  // namespace geometry

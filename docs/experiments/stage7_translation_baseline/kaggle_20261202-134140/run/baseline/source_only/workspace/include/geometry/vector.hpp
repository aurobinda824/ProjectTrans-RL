#pragma once

namespace geometry {
namespace vector {

class Vec2 {
public:
    Vec2(float x, float y);
    float x() const;
    float y() const;
    Vec2 operator+(const Vec2& other) const;
    Vec2 operator-(const Vec2& other) const;
    Vec2 scale(float factor) const;
    float dot(const Vec2& other) const;
    float cross(const Vec2& other) const;
    float norm() const;
    std::string to_string() const;

private:
    float x_;
    float y_;
};

extern const Vec2 ORIGIN;

} // namespace vector
} // namespace geometry

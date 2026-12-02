#include "geometry/shapes.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace geometry {
namespace shapes {

std::string Shape::describe() const {
    char buf[256];
    std::snprintf(buf, sizeof buf, "%s: area=%.3f perimeter=%.3f", name().c_str(), area(), perimeter());
    return buf;
}

Polygon::Polygon(const std::vector<Vec2>& vertices) : vertices_(vertices) {
    if (vertices_.size() < 3) {
        throw std::invalid_argument("a polygon needs at least 3 vertices");
    }
}

std::vector<Vec2> Polygon::vertices() const { return vertices_; }

double Polygon::area() const {
    const std::size_t n = vertices_.size();
    double twice = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        twice += vertices_[i].cross(vertices_[(i + 1) % n]);
    }
    return std::fabs(twice) / 2.0;
}

double Polygon::perimeter() const {
    const std::size_t n = vertices_.size();
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        total += (vertices_[(i + 1) % n] - vertices_[i]).norm();
    }
    return total;
}

Vec2 Polygon::centroid() const {
    Vec2 total = geometry::vector::ORIGIN;
    for (const Vec2& v : vertices_) {
        total = total + v;
    }
    return total.scale(1.0 / static_cast<double>(vertices_.size()));
}

namespace {
std::vector<Vec2> corners(double width, double height, const Vec2& origin) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("width and height must be positive");
    }
    return {origin, origin + Vec2(width, 0.0), origin + Vec2(width, height), origin + Vec2(0.0, height)};
}
}  // namespace

Rectangle::Rectangle(double width_, double height_, const Vec2& origin)
    : Polygon(corners(width_, height_, origin)), width(width_), height(height_) {}

double Rectangle::area() const { return width * height; }

}  // namespace shapes
}  // namespace geometry

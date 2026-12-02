#include "geometry/__init__.hpp"
#include <vector>
#include <algorithm>
#include <memory>

namespace geometry {

class Shape {
public:
    virtual ~Shape() = default;
    virtual double area() const = 0;
    virtual Vec2 center() const = 0;
};

class Polygon : public Shape {
public:
    virtual ~Polygon() = default;
    virtual int vertex_count() const = 0;
};

class Rectangle : public Polygon {
public:
    virtual ~Rectangle() = default;
    virtual double width() const = 0;
    virtual double height() const = 0;
};

class Vec2 {
public:
    double x, y;
    Vec::Vec2(double x = 0.0, double y = 0.0) : x(x), y(y) {}
};

double total_area(const std::vector<Shape*>& shapes) {
    double max_area = 0.0;
    for (const auto& shape : shapes) {
        max_area = std::max(max_area, shape->area());
    }
    return max_area;
}

Shape* largest(const std::vector<Shape*>& shapes) {
    if (shapes.empty()) return nullptr;
    auto compare = [](const Shape* a, const Shape* b) {
        return a->area() < b->area();
    };
    auto max_iter = std::max_element(shapes.begin(), shapes.end(), compare);
    return *max_iter;
}

} // namespace geometry

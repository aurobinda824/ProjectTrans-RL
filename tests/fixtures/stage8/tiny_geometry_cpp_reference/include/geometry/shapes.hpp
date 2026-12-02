#pragma once

#include <string>
#include <vector>

#include "geometry/vector.hpp"

namespace geometry {
namespace shapes {

using geometry::vector::Vec2;

class Shape {
public:
    virtual ~Shape() = default;
    virtual double area() const = 0;
    virtual double perimeter() const = 0;
    virtual std::string name() const { return "shape"; }
    std::string describe() const;
};

class Polygon : public Shape {
public:
    explicit Polygon(const std::vector<Vec2>& vertices);
    std::vector<Vec2> vertices() const;
    double area() const override;
    double perimeter() const override;
    Vec2 centroid() const;
    std::string name() const override { return "polygon"; }

private:
    std::vector<Vec2> vertices_;
};

class Rectangle : public Polygon {
public:
    Rectangle(double width, double height, const Vec2& origin = geometry::vector::ORIGIN);
    double area() const override;
    std::string name() const override { return "rectangle"; }

    double width;
    double height;
};

}  // namespace shapes
}  // namespace geometry

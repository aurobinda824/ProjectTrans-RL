#pragma once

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
    Vec2(double x = 0.0, double y = 0.0);
};

double total_area(const std::vector<Shape*>& shapes);
Shape* largest(const std::vector<Shape*>& shapes);

} // namespace geometry

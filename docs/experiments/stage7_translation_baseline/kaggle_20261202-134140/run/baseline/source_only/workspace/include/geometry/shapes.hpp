#pragma once

#include <vector>
#include <cmath>
#include "geometry/vector.hpp"

namespace geometry {
    namespace shapes {
        class Shape {
        public:
            virtual ~Shape() = default;
            virtual float area() const = 0;
            virtual float perimeter() const = 0;
            std::string describe() const;
        protected:
            std::string name;
        };

        class Polygon : public Shape {
        public:
            Polygon(const std::vector<Vec2>& vertices);
            std::vector<Vec2> vertices() const;
            float area() const override;
            float perimeter() const override;
            Vec2 centroid() const;
        private:
            std::vector<Vec2> _vertices;
        };

        class Rectangle : public Polygon {
        public:
            Rectangle(float width, float height, const Vec2& origin = ORIGIN);
            float area() const override;
        private:
            float width;
            float height;
        };
    }
}

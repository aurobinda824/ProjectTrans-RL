#include "geometry/shapes.hpp"
#include <cmath>
#include <string>
#include <vector>
#include <numeric>

namespace geometry {
    namespace shapes {
        std::string Shape::describe() const {
            return std::string(name) + ": area=" + std::to_string(area()) + " perimeter=" + std::to_string(perimeter());
        }

        Polygon::Polygon(const std::vector<Vec2>& vertices) : _vertices(vertices) {
            if (_vertices.size() < 3) {
                throw std::invalid_argument("a polygon needs at least 3 vertices");
            }
        }

        std::vector<Vec2> Polygon::vertices() const {
            return _vertices;
        }

        float Polygon::area() const {
            float twice = 0.0f;
            size_t n = _vertices.size();
            for (size_t i = 0; i < n; ++i) {
                const Vec2& v1 = _vertices[i];
                const Vec2& v2 = _vertices[(i + 1) % n];
                twice += v1.cross(v2);
            }
            return std::abs(twice) / 2.0f;
        }

        float Polygon::perimeter() const {
            float total = 0.0f;
            size_t n = _vertices.size();
            for (size_t i = 0; i < n; ++i) {
                const Vec2& v1 = _vertices[i];
                const Vec2& v2 = _vertices[(i + 1) % n];
                total += (v2 - v1).norm();
            }
            return total;
        }

        Vec2 Polygon::centroid() const {
            Vec2 total = ORIGIN;
            for (const Vec2& v : _vertices) {
                total += v;
            }
            return total.scale(1.0f / static_cast<float>(_vertices.size()));
        }

        Rectangle::Rectangle(float width, float height, const Vec2& origin) : width(width), height(height) {
            if (width <= 0.0f || height <= 0.0f) {
                throw std::invalid_argument("width and height must be positive");
            }
            std::vector<Vec2> vertices = {
                origin,
                origin + Vec2(width, 0.0f),
                origin + Vec2(width, height),
                origin + Vec2(0.0f, height)
            };
            Polygon::Polygon(vertices);
        }

        float Rectangle::area() const {
            return width * height;
        }
    }
}

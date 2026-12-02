#include "geometry/stats.hpp"
#include <vector>
#include <algorithm>
#include <stdexcept>

namespace geometry {
    namespace stats {

        float total_area(const std::vector<Shape>& shapes) {
            float total = 0.0f;
            for (const auto& shape : shapes) {
                total += shape.area();
            }
            return total;
        }

        Shape* largest(const std::vector<Shape>& shapes) {
            if (shapes.empty()) {
                return nullptr;
            }

            Shape* best = const_cast<Shape*>(std::addressof(shapes[0]));
            for (size_t i = 1; i < shapes.size(); ++i) {
                if (shapes[i].area() > best->area()) {
                    best = const_cast<Shape*>(std::addressof(shapes[i]));
                }
            }
            return best;
        }

        std::vector<Shape> by_area(const std::vector<Shape>& shapes) {
            std::vector<Shape> result = shapes;
            std::sort(result.begin(), result.end(), [](const Shape& a, const Shape& b) {
                return a.area() < b.area();
            });
            return result;
        }

        std::vector<Vec2> offsets(const std::vector<Vec2>& points, const Vec2& step) {
            std::vector<Vec2> result;
            for (size_t i = 0; i < points.size(); ++i) {
                Vec2 shifted = points[i] + step.scale(static_cast<float>(i));
                result.push_back(shifted);
            }
            return result;
        }

    } // namespace stats
} // namespace geometry

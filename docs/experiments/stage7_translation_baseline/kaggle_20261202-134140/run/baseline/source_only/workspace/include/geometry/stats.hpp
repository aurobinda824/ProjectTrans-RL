#pragma once

namespace geometry {
    namespace stats {

        float total_area(const std::vector<Shape>& shapes);
        Shape* largest(const std::vector<Shape>& shapes);
        std::vector<Shape> by_area(const std::vector<Shape>& shapes);
        std::vector<Vec2> offsets(const std::vector<Vec2>& points, const Vec2& step);

    } // namespace stats
} // namespace geometry

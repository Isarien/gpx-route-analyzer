"""
GPX Route Analyzer

A comprehensive GPS route analysis tool for detecting significant climbs and descents
from GPX files, with categorization according to cycling standards.

This module provides functionality to:
- Parse GPX files and extract GPS waypoints
- Detect significant climbs and descents with customizable parameters
- Categorize climbs according to Tour de France standards
- Calculate comprehensive route statistics
- Generate detailed analysis reports

Author: Olivier FLAMENT
License: MIT
Version: 1.0.0
"""

import gpxpy
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Climb:
    """
    Data structure representing a detected climb segment.

    Attributes:
        start_km: Starting position in kilometers
        end_km: Ending position in kilometers
        length_m: Length of the climb in meters
        elevation_gain_m: Total elevation gain in meters
        avg_gradient: Average gradient as percentage
        start_elevation: Elevation at start point in meters
        end_elevation: Elevation at end point in meters
        start_lat: Latitude of start point
        start_lon: Longitude of start point
        end_lat: Latitude of end point
        end_lon: Longitude of end point
        category: Climb category according to Tour de France standards
    """
    start_km: float
    end_km: float
    length_m: float
    elevation_gain_m: float
    avg_gradient: float
    start_elevation: float
    end_elevation: float
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float
    category: str


@dataclass
class Descent:
    """
    Data structure representing a detected descent segment.

    Attributes:
        start_km: Starting position in kilometers
        end_km: Ending position in kilometers
        length_m: Length of the descent in meters
        elevation_loss_m: Total elevation loss in meters
        avg_gradient: Average gradient as percentage (negative)
        start_elevation: Elevation at start point in meters
        end_elevation: Elevation at end point in meters
        start_lat: Latitude of start point
        start_lon: Longitude of start point
        end_lat: Latitude of end point
        end_lon: Longitude of end point
    """
    start_km: float
    end_km: float
    length_m: float
    elevation_loss_m: float
    avg_gradient: float
    start_elevation: float
    end_elevation: float
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float


@dataclass
class GPSPoint:
    """
    Data structure representing a GPS waypoint.

    Attributes:
        latitude: Latitude in decimal degrees
        longitude: Longitude in decimal degrees
        elevation: Elevation in meters
        cumulative_distance: Cumulative distance from start in meters
    """
    latitude: float
    longitude: float
    elevation: float
    cumulative_distance: float


class RouteAnalyzer:
    """
    GPS route analyzer for detecting significant climbs and descents from GPX files.

    This class provides comprehensive analysis capabilities including:
    - Precise detection of climbs and descents
    - Elevation data smoothing
    - Climb categorization according to professional cycling standards
    - Statistical analysis of route characteristics

    The analyzer uses configurable parameters to fine-tune detection sensitivity
    and can handle various types of GPS data quality issues.
    """

    # Tour de France climb categories thresholds
    CLIMB_CATEGORIES = {
        'HC': {'min_length_km': 8.0, 'min_gradient': 7.0},  # Hors Catégorie
        '1': {'min_length_km': 6.0, 'min_gradient': 6.0},  # Category 1
        '2': {'min_length_km': 4.0, 'min_gradient': 5.0},  # Category 2
        '3': {'min_length_km': 2.0, 'min_gradient': 4.0},  # Category 3
        '4': {'min_length_km': 1.0, 'min_gradient': 3.0},  # Category 4
    }

    def __init__(self,
                 min_gradient: float = 3.0,
                 min_length: float = 500.0,
                 end_tolerance: float = 1.0,
                 max_negative_drop: float = 20.0,
                 smoothing_window: int = 5,
                 gradient_window: int = 10):
        """
        Initialize the route analyzer with detection parameters.

        Args:
            min_gradient: Minimum gradient in % to detect a climb/descent
            min_length: Minimum length in meters for a climb/descent
            end_tolerance: Gradient tolerance in % to mark segment end
            max_negative_drop: Maximum negative elevation drop tolerated in meters
            smoothing_window: Window size for elevation data smoothing
            gradient_window: Window size for gradient calculation

        Raises:
            ValueError: If any parameter is negative or invalid
        """
        # Validate parameters
        if min_gradient < 0:
            raise ValueError("min_gradient must be positive")
        if min_length <= 0:
            raise ValueError("min_length must be positive")
        if smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1")
        if gradient_window < 1:
            raise ValueError("gradient_window must be at least 1")

        self.min_gradient = min_gradient
        self.min_length = min_length
        self.end_tolerance = end_tolerance
        self.max_negative_drop = max_negative_drop
        self.gradient_window = gradient_window
        self.smoothing_window = smoothing_window

        # Initialize data containers
        self.points: List[GPSPoint] = []
        self.climbs: List[Climb] = []
        self.descents: List[Descent] = []
        self.smoothed_elevations: List[float] = []

        logger.info(f"RouteAnalyzer initialized with min_gradient={min_gradient}%, "
                    f"min_length={min_length}m")

    def load_gpx(self, filepath: str) -> None:
        """
        Load a GPX file and extract GPS waypoints.

        Args:
            filepath: Path to the GPX file

        Raises:
            FileNotFoundError: If the GPX file doesn't exist
            ValueError: If no GPS points are found in the file
            gpxpy.GPXException: If the GPX file is malformed
        """
        self.points.clear()

        try:
            with open(filepath, 'r', encoding='utf-8') as gpx_file:
                gpx = gpxpy.parse(gpx_file)

                point_count = 0
                for track in gpx.tracks:
                    for segment in track.segments:
                        for point in segment.points:
                            self.points.append(GPSPoint(
                                latitude=point.latitude,
                                longitude=point.longitude,
                                elevation=point.elevation or 0.0,
                                cumulative_distance=0.0
                            ))
                            point_count += 1

        except FileNotFoundError:
            logger.error(f"GPX file not found: {filepath}")
            raise
        except Exception as e:
            logger.error(f"Error parsing GPX file {filepath}: {e}")
            raise

        if not self.points:
            raise ValueError("No GPS points found in the file")

        logger.info(f"Loaded {len(self.points)} GPS points from {filepath}")
        self._calculate_distances()

    def _calculate_distances(self) -> None:
        """
        Calculate cumulative distance for each GPS point using Haversine formula.

        This method computes the cumulative distance from the start point to each
        subsequent point, taking into account the Earth's curvature.
        """
        if len(self.points) < 2:
            logger.warning("Not enough points to calculate distances")
            return

        self.points[0].cumulative_distance = 0.0

        for i in range(1, len(self.points)):
            distance = self._haversine_distance(
                self.points[i - 1].latitude, self.points[i - 1].longitude,
                self.points[i].latitude, self.points[i].longitude
            )
            self.points[i].cumulative_distance = (
                    self.points[i - 1].cumulative_distance + distance
            )

        total_distance = self.points[-1].cumulative_distance / 1000.0
        logger.info(f"Total route distance: {total_distance:.2f} km")

    def _haversine_distance(self, lat1: float, lon1: float,
                            lat2: float, lon2: float) -> float:
        """
        Calculate the great circle distance between two GPS points.

        Uses the Haversine formula to compute the distance between two points
        on the Earth's surface given their latitude and longitude coordinates.

        Args:
            lat1: Latitude of first point in decimal degrees
            lon1: Longitude of first point in decimal degrees
            lat2: Latitude of second point in decimal degrees
            lon2: Longitude of second point in decimal degrees

        Returns:
            Distance between the two points in meters
        """
        # Earth's radius in meters
        EARTH_RADIUS = 6371000

        # Convert to radians
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)

        # Haversine formula
        a = (math.sin(dlat / 2) ** 2 +
             math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2) ** 2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

        return EARTH_RADIUS * c

    def smooth_elevation_data(self) -> None:
        """
        Apply moving average smoothing to elevation data.

        This method reduces noise in GPS elevation data by applying a moving
        average filter. The smoothed data is used for more accurate gradient
        calculations and segment detection.

        The smoothing window size is configurable during initialization.
        """
        self.smoothed_elevations.clear()

        for i in range(len(self.points)):
            # Calculate window boundaries
            start = max(0, i - self.smoothing_window // 2)
            end = min(len(self.points), i + self.smoothing_window // 2 + 1)

            # Extract elevations in the window
            window_elevations = [self.points[j].elevation for j in range(start, end)]

            # Calculate average
            smoothed_elevation = sum(window_elevations) / len(window_elevations)
            self.smoothed_elevations.append(smoothed_elevation)

        logger.info(f"Applied elevation smoothing with window size {self.smoothing_window}")

    def _calculate_gradient(self, start_idx: int, end_idx: int) -> float:
        """
        Calculate gradient between two points.

        Args:
            start_idx: Index of starting point
            end_idx: Index of ending point

        Returns:
            Gradient as percentage (positive for uphill, negative for downhill)
        """
        if start_idx >= end_idx or end_idx >= len(self.points):
            return 0.0

        elevation_diff = self.points[end_idx].elevation - self.points[start_idx].elevation
        distance_diff = (self.points[end_idx].cumulative_distance -
                         self.points[start_idx].cumulative_distance)

        if distance_diff == 0:
            return 0.0

        return (elevation_diff / distance_diff) * 100

    def _get_smoothed_gradient(self, idx: int) -> float:
        """
        Calculate smoothed gradient for a given point.

        This method computes the gradient over a window of points centered
        on the given index, providing more stable gradient values.

        Args:
            idx: Index of the point for which to calculate gradient

        Returns:
            Smoothed gradient as percentage
        """
        half_window = self.gradient_window // 2
        start = max(0, idx - half_window)
        end = min(len(self.points) - 1, idx + half_window)

        return self._calculate_gradient(start, end)

    def _classify_climb(self, length_km: float, avg_gradient: float) -> str:
        """
        Classify a climb according to Tour de France standards.

        The classification system is based on both length and average gradient,
        following the standards used in professional cycling.

        Args:
            length_km: Length of the climb in kilometers
            avg_gradient: Average gradient as percentage

        Returns:
            Climb category ('HC', '1', '2', '3', '4', or 'Unclassified')
        """
        for category, thresholds in self.CLIMB_CATEGORIES.items():
            if (length_km >= thresholds['min_length_km'] and
                    avg_gradient >= thresholds['min_gradient']):
                return category

        return "Unclassified"

    def detect_climbs(self) -> None:
        """
        Detect significant climbs in the route.

        This method analyzes the route to identify sustained uphill sections
        that meet the minimum criteria for length, gradient, and elevation gain.

        The algorithm:
        1. Scans for points where gradient exceeds minimum threshold
        2. Follows the climb while tracking elevation and negative drops
        3. Ends when gradient becomes too negative or elevation drops too much
        4. Validates the segment against minimum criteria
        5. Classifies valid climbs according to cycling standards
        """
        self.climbs.clear()

        if len(self.points) < 2:
            logger.warning("Not enough points to detect climbs")
            return

        i = 0
        climb_count = 0

        while i < len(self.points) - 1:
            # Look for start of a climb
            if self._get_smoothed_gradient(i) >= self.min_gradient:
                start_idx = i
                max_elevation = self.points[i].elevation
                current_negative_drop = 0.0

                # Follow the climb
                while i < len(self.points) - 1:
                    i += 1
                    current_elevation = self.points[i].elevation
                    current_gradient = self._get_smoothed_gradient(i)

                    # Track maximum elevation reached
                    if current_elevation > max_elevation:
                        max_elevation = current_elevation
                        current_negative_drop = 0.0
                    else:
                        current_negative_drop += (max_elevation - current_elevation)

                    # Stop conditions: gradient too negative or excessive elevation drop
                    if (current_gradient <= -self.end_tolerance or
                            current_negative_drop > self.max_negative_drop):
                        # Backtrack to find the true summit
                        while (i > start_idx and
                               self.points[i].elevation < self.points[i - 1].elevation):
                            i -= 1
                        break

                # Validate the climb
                end_idx = i
                distance = (self.points[end_idx].cumulative_distance -
                            self.points[start_idx].cumulative_distance)
                elevation_gain = (self.points[end_idx].elevation -
                                  self.points[start_idx].elevation)

                if distance >= self.min_length and elevation_gain > 0:
                    avg_gradient = (elevation_gain / distance) * 100

                    # Accept climbs that meet basic criteria
                    if avg_gradient >= self.min_gradient:
                        length_km = distance / 1000.0
                        category = self._classify_climb(length_km, avg_gradient)

                        climb = Climb(
                            start_km=self.points[start_idx].cumulative_distance / 1000.0,
                            end_km=self.points[end_idx].cumulative_distance / 1000.0,
                            length_m=distance,
                            elevation_gain_m=elevation_gain,
                            avg_gradient=avg_gradient,
                            start_elevation=self.points[start_idx].elevation,
                            end_elevation=self.points[end_idx].elevation,
                            start_lat=self.points[start_idx].latitude,
                            start_lon=self.points[start_idx].longitude,
                            end_lat=self.points[end_idx].latitude,
                            end_lon=self.points[end_idx].longitude,
                            category=category
                        )
                        self.climbs.append(climb)
                        climb_count += 1

                        logger.debug(f"Detected climb {climb_count}: "
                                     f"{length_km:.1f}km, {avg_gradient:.1f}%, "
                                     f"category {category}")
            else:
                i += 1

        logger.info(f"Detected {len(self.climbs)} significant climbs")

    def detect_descents(self) -> None:
        """
        Detect significant descents in the route.

        This method identifies sustained downhill sections that meet minimum
        criteria for length, gradient, and elevation loss.

        The algorithm follows similar logic to climb detection but looks for
        negative gradients and tracks elevation loss instead of gain.
        """
        self.descents.clear()

        if len(self.points) < 2:
            logger.warning("Not enough points to detect descents")
            return

        i = 0
        descent_count = 0

        while i < len(self.points) - 1:
            gradient = self._get_smoothed_gradient(i)

            # Start of potential descent
            if gradient <= -self.min_gradient:
                start_idx = i
                min_elevation = self.points[i].elevation
                positive_gain = 0.0

                # Follow the descent
                while i < len(self.points) - 1:
                    i += 1
                    current_gradient = self._get_smoothed_gradient(i)
                    current_elevation = self.points[i].elevation

                    # Track minimum elevation and positive gains
                    if current_elevation < min_elevation:
                        min_elevation = current_elevation
                        positive_gain = 0.0
                    else:
                        positive_gain += current_elevation - min_elevation

                    # Stop conditions
                    if (current_gradient >= self.end_tolerance or
                            positive_gain > self.max_negative_drop):
                        break

                # Validate the descent
                end_idx = i
                distance = (self.points[end_idx].cumulative_distance -
                            self.points[start_idx].cumulative_distance)
                elevation_loss = (self.points[start_idx].elevation -
                                  self.points[end_idx].elevation)

                # Criteria for significant descent
                if (distance >= self.min_length and
                        elevation_loss > 15 and
                        (elevation_loss / distance) * 100 > 2):
                    avg_gradient = -(elevation_loss / distance) * 100

                    descent = Descent(
                        start_km=self.points[start_idx].cumulative_distance / 1000.0,
                        end_km=self.points[end_idx].cumulative_distance / 1000.0,
                        length_m=distance,
                        elevation_loss_m=elevation_loss,
                        avg_gradient=avg_gradient,
                        start_elevation=self.points[start_idx].elevation,
                        end_elevation=self.points[end_idx].elevation,
                        start_lat=self.points[start_idx].latitude,
                        start_lon=self.points[start_idx].longitude,
                        end_lat=self.points[end_idx].latitude,
                        end_lon=self.points[end_idx].longitude
                    )
                    self.descents.append(descent)
                    descent_count += 1

                    logger.debug(f"Detected descent {descent_count}: "
                                 f"{distance / 1000:.1f}km, {avg_gradient:.1f}%")
            else:
                i += 1

        logger.info(f"Detected {len(self.descents)} significant descents")

    def analyze_route(self) -> None:
        """
        Perform complete route analysis.

        This method executes the full analysis pipeline:
        1. Smooth elevation data
        2. Detect climbs
        3. Detect descents

        Call this method after loading GPX data to perform the analysis.
        """
        logger.info("Starting complete route analysis")

        self.smooth_elevation_data()
        self.detect_climbs()
        self.detect_descents()

        logger.info("Route analysis completed")

    def get_route_statistics(self) -> Dict[str, Any]:
        """
        Calculate comprehensive route statistics.

        Returns:
            Dictionary containing all route statistics including:
            - Total distance and elevation data
            - Climb and descent counts and categorization
            - Gradient information
        """
        if not self.points:
            return {}

        # Total distance
        total_distance = self.points[-1].cumulative_distance

        # Calculate precise elevation gains/losses from smoothed data
        positive_elevation = 0.0
        negative_elevation = 0.0

        if self.smoothed_elevations:
            for i in range(1, len(self.smoothed_elevations)):
                diff = self.smoothed_elevations[i] - self.smoothed_elevations[i - 1]
                if diff > 0:
                    positive_elevation += diff
                else:
                    negative_elevation += abs(diff)

        # Elevation extremes
        elevations = [p.elevation for p in self.points]
        min_elevation = min(elevations)
        max_elevation = max(elevations)

        # Overall gradient
        overall_gradient = 0.0
        if total_distance > 0:
            elevation_diff = self.points[-1].elevation - self.points[0].elevation
            overall_gradient = (elevation_diff / total_distance) * 100

        # Climb categorization
        climb_categories = {"HC": 0, "1": 0, "2": 0, "3": 0, "4": 0, "Unclassified": 0}
        for climb in self.climbs:
            if climb.category in climb_categories:
                climb_categories[climb.category] += 1

        return {
            "total_distance_m": total_distance,
            "total_distance_km": total_distance / 1000.0,
            "positive_elevation_m": positive_elevation,
            "negative_elevation_m": negative_elevation,
            "min_elevation_m": min_elevation,
            "max_elevation_m": max_elevation,
            "overall_gradient_percent": overall_gradient,
            "climb_count": len(self.climbs),
            "descent_count": len(self.descents),
            "climbs_by_category": climb_categories
        }

    def generate_report(self) -> str:
        """
        Generate a comprehensive analysis report.

        Returns:
            Formatted text report containing all analysis results
        """
        if not self.points:
            return "No data loaded"

        stats = self.get_route_statistics()

        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("GPS ROUTE ANALYSIS REPORT")
        report_lines.append("=" * 60)
        report_lines.append("")

        # Global statistics
        report_lines.append("📊 ROUTE STATISTICS")
        report_lines.append("-" * 30)
        report_lines.append(f"Total distance: {stats['total_distance_km']:.2f} km")
        report_lines.append(f"Positive elevation: {stats['positive_elevation_m']:.0f} m")
        report_lines.append(f"Negative elevation: {stats['negative_elevation_m']:.0f} m")
        report_lines.append(f"Elevation range: {stats['min_elevation_m']:.0f} m - "
                            f"{stats['max_elevation_m']:.0f} m")
        report_lines.append(f"Overall gradient: {stats['overall_gradient_percent']:.1f}%")
        report_lines.append("")

        # Significant climbs
        report_lines.append("⛰️  SIGNIFICANT CLIMBS")
        report_lines.append("-" * 30)
        report_lines.append(f"Total count: {stats['climb_count']}")

        if stats['climb_count'] > 0:
            report_lines.append("\nDistribution by category:")
            for category, count in stats['climbs_by_category'].items():
                if count > 0:
                    report_lines.append(f"  Category {category}: {count} climb(s)")

            report_lines.append("\nClimb details:")
            for i, climb in enumerate(self.climbs, 1):
                report_lines.append(f"\n{i}. Category {climb.category} climb")
                report_lines.append(f"   Location: km {climb.start_km:.1f} → {climb.end_km:.1f}")
                report_lines.append(f"   Length: {climb.length_m:.0f} m ({climb.length_m / 1000:.1f} km)")
                report_lines.append(f"   Elevation gain: {climb.elevation_gain_m:.0f} m")
                report_lines.append(f"   Average gradient: {climb.avg_gradient:.1f}%")
                report_lines.append(f"   Elevation: {climb.start_elevation:.0f} m → "
                                    f"{climb.end_elevation:.0f} m")

        report_lines.append("")

        # Significant descents
        report_lines.append("🏔️  SIGNIFICANT DESCENTS")
        report_lines.append("-" * 30)
        report_lines.append(f"Total count: {stats['descent_count']}")

        if stats['descent_count'] > 0:
            report_lines.append("\nDescent details:")
            for i, descent in enumerate(self.descents, 1):
                report_lines.append(f"\n{i}. Descent")
                report_lines.append(f"   Location: km {descent.start_km:.1f} → {descent.end_km:.1f}")
                report_lines.append(f"   Length: {descent.length_m:.0f} m ({descent.length_m / 1000:.1f} km)")
                report_lines.append(f"   Elevation loss: {descent.elevation_loss_m:.0f} m")
                report_lines.append(f"   Average gradient: {descent.avg_gradient:.1f}%")
                report_lines.append(f"   Elevation: {descent.start_elevation:.0f} m → "
                                    f"{descent.end_elevation:.0f} m")

        report_lines.append("")
        report_lines.append("=" * 60)

        return "\n".join(report_lines)


def main():
    """
    Example usage of the RouteAnalyzer.

    This function demonstrates how to use the RouteAnalyzer class to
    analyze a GPX route and generate a comprehensive report.
    """
    # Create sample data for demonstration
    sample_file = "test_tour_enfant.gpx"

    # Initialize analyzer with custom parameters
    analyzer = RouteAnalyzer(
        min_gradient=3.0,  # Minimum 3% gradient
        min_length=500.0,  # Minimum 500m length
        end_tolerance=2.0,  # 2% tolerance for segment end
        max_negative_drop=50.0  # Maximum 50m negative drop
    )

    try:
        # Load and analyze the GPX file
        logger.info(f"🔍 Loading GPX file: {sample_file}")
        analyzer.load_gpx(sample_file)
        logger.info(f"✅ Loaded {len(analyzer.points)} GPS points")

        # Perform complete analysis
        logger.info("🔍 Analyzing route...")
        analyzer.analyze_route()

        # Generate and display report
        print(analyzer.generate_report())

        # Display summary statistics
        stats = analyzer.get_route_statistics()
        print(f"\n📈 SUMMARY:")
        print(f"   • Route: {stats['total_distance_km']:.1f} km")
        print(f"   • {stats['climb_count']} significant climb(s)")
        print(f"   • {stats['descent_count']} significant descent(s)")
        print(f"   • Total elevation: +{stats['positive_elevation_m']:.0f}m / "
              f"-{stats['negative_elevation_m']:.0f}m")

        # Display climb categories breakdown
        if stats['climb_count'] > 0:
            print(f"\n🏔️ CLIMB CATEGORIES:")
            for category, count in stats['climbs_by_category'].items():
                if count > 0:
                    print(f"   • Category {category}: {count}")

    except FileNotFoundError:
        logger.error("GPX file not found. Please check the file path.")
    except ValueError as e:
        logger.error(f"Data error: {e}")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        logger.info("Make sure gpxpy is installed: pip install gpxpy")


if __name__ == "__main__":
    main()
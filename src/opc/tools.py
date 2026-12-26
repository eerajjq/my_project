from pydantic import BaseModel, Field, computed_field
import json
from collections import defaultdict
import opc.inventory as inventory

class HotelStay(BaseModel):
    hotel_name: str
    city: str
    nightly_rate: float = Field(gt=0)
    nights: int = Field(gt=0)

class HotelStayTotal(BaseModel):
    hotel_name: str
    city: str
    nights: int
    nightly_rate: float
    subtotal: float
    taxes_and_fees: float = 0.0
    total: float

class CitySubtotal(BaseModel):
    city: str
    stay_count: int
    subtotal: float
    taxes_and_fees: float
    total: float

class HotelCostReport(BaseModel):
    currency: str = "USD"
    per_hotel_totals: list[HotelStayTotal]
    city_subtotals: list[CitySubtotal]
    itinerary_grand_total: float | None = None
    same_city_collision: bool = False
    pricing_basis: str = "deterministic_tool_output"
    notes: list[str] = Field(default_factory=list)

    @computed_field
    @property
    def is_multi_city(self) -> bool:
        return len(self.city_subtotals) > 1

def lookup_hotels(city: str, max_rate: float) -> list:
    """Look up hotels in a single city at or below a maximum nightly rate.

    Intended for deterministic hotel inventory lookups where pricing must come
    from authoritative records rather than estimates. Filters ``inventory.HOTELS``
    using a case-insensitive exact match on ``city`` and an inclusive cap on
    ``nightly_rate``.

    Args:
        city: Target city name to match (single city per call; pass one call
            per city if comparing multiple destinations).
        max_rate: Maximum acceptable nightly rate in the inventory's currency.
            Hotels with ``nightly_rate <= max_rate`` are included.

    Returns:
        A list of matching hotel dictionaries from ``inventory.HOTELS``. Returns
        an empty list if no properties match or ``inventory.HOTELS`` is empty.

    Notes:
        - Do not aggregate or average rates across competing hotels returned
          for the same city.
        - Does not check room availability, taxes/fees, or multi-night totals.
    """
    return[
        hotel for hotel in inventory.HOTELS
        if hotel["city"].lower() == city.lower()
        and hotel["nightly_rate"] <= max_rate
    ]

def calculate_hotel_cost(selected_hotels: list[HotelStay]) -> str:
    
    """Calculate hotel costs for selected hotel stays.
    
        Use this tool when hotel names, cities, nightly rates
        and number of nights are known.
    
        Never invent missing rates or number of nights.
        Multiple hotels in the same city are treated as
        competing options, not consecutive stays.
    
        Args:
            selected_hotels: List of HotelStay objects, each
                containing hotel_name, city, nightly_rate
                in USD, and nights.
    
        Returns:
            A JSON string containing:
                - per_hotel_totals: Cost of each hotel stay.
                - city_subtotals: Aggregated costs by city.
                - itinerary_grand_total: Combined itinerary cost,
                or null when competing hotel options exist.
                - same_city_collision: Whether multiple hotels
                exist for the same city.
                - notes: Pricing warnings and clarifications.
        """
    per_hotel: list[HotelStayTotal] = []
    by_city_subtotal: dict[str, float] = defaultdict(float)
    by_city_fees: dict[str, float] = defaultdict(float)
    by_city_count: dict[str, int] = defaultdict(int)
    notes: list[str] = []

    for stay in selected_hotels:
        subtotal = round(stay.nightly_rate * stay.nights, 2)
        fees = 0.0
        per_hotel.append(
            HotelStayTotal(
                hotel_name=stay.hotel_name,
                city=stay.city,
                nights=stay.nights,
                nightly_rate=stay.nightly_rate,
                subtotal=subtotal,
                taxes_and_fees=fees,
                total=round(subtotal + fees, 2),
            )
        )
        by_city_subtotal[stay.city] = round(by_city_subtotal[stay.city] + subtotal, 2)
        by_city_fees[stay.city] = round(by_city_fees[stay.city] + fees, 2)
        by_city_count[stay.city] += 1

    city_subtotals = [
        CitySubtotal(
            city=city,
            stay_count=by_city_count[city],
            subtotal=by_city_subtotal[city],
            taxes_and_fees=by_city_fees[city],
            total=round(by_city_subtotal[city] + by_city_fees[city], 2),
        )
        for city in by_city_subtotal
    ]

    same_city_collision = any(c.stay_count > 1 for c in city_subtotals)
    if same_city_collision:
        itinerary_grand_total = None
        notes.append(
            "Multiple stays passed for the same city; grand total suppressed. "
            "Treat per_hotel_totals as competing options unless confirmed sequential."
        )
    else:
        itinerary_grand_total = round(sum(c.total for c in city_subtotals), 2)

    report = HotelCostReport(
        per_hotel_totals=per_hotel,
        city_subtotals=city_subtotals,
        itinerary_grand_total=itinerary_grand_total,
        same_city_collision=same_city_collision,
        notes=notes,
    )
    return json.dumps(report.model_dump(mode="json"))
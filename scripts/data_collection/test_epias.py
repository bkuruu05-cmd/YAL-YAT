from src.epias_api import EpiasAPI


api = EpiasAPI()

data = api.get_system_direction(
    "2026-09-05T00:00:00+03:00",
    "2026-09-05T23:59:59+03:00"
)

print(data)
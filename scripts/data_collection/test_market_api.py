from src.epias_api import EpiasAPI


api = EpiasAPI()

START = "2026-09-01T00:00:00+03:00"
END = "2026-09-02T23:59:59+03:00"


print("\nPTF")
print("=" * 50)

data = api.get_ptf(START, END)

print("Kayıt:", len(data.get("items", [])))
print(data.get("items", [])[:2])


print("\nSMF")
print("=" * 50)

data = api.get_smf(START, END)

print("Kayıt:", len(data.get("items", [])))
print(data.get("items", [])[:2])


print("\nKGÜP")
print("=" * 50)

data = api.get_kgup(START, END)

print("Kayıt:", len(data.get("items", [])))
print(data.get("items", [])[:2])


print("\nLOAD FORECAST")
print("=" * 50)

data = api.get_load_forecast(START, END)

print("Kayıt:", len(data.get("items", [])))
print(data.get("items", [])[:2])


print("\nGENERATION")
print("=" * 50)

data = api.get_realtime_generation(START, END)

print("Kayıt:", len(data.get("items", [])))
print(data.get("items", [])[:2])
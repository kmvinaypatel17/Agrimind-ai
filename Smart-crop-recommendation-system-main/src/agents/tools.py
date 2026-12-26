import httpx

def weather(city):
    geo = httpx.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": city, "count": 1}).json()
    if not geo.get("results"):
        return f"City not found: {city}"
    p = geo["results"][0]
    now = httpx.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": p["latitude"], "longitude": p["longitude"],
        "current": "temperature_2m,relative_humidity_2m"}).json()["current"]
    return f"{p['name']}, {p.get('country', '')} now: {now['temperature_2m']} C, humidity {now['relative_humidity_2m']}%"

def web(query):
    from ddgs import DDGS
    return "\n".join(f"{r['title']}: {r['body']} ({r['href']})" for r in DDGS().text(query, max_results=4))

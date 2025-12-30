from django.shortcuts import render
import json
from django.http import JsonResponse

JSON_PATH = r"C:\Storage\Semester Project\Dynamic Traffic\traffic_density.json"

def index(request):
    return render(request, "dashboard/index.html")

def live_density(request):
    try:
        with open(JSON_PATH, "r") as f:
            data = json.load(f)
        return JsonResponse(data)
    except FileNotFoundError:
        return JsonResponse({"error": "JSON not found"}, status=404)
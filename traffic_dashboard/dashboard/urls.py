from django.urls import path
from .views import live_density, index

urlpatterns = [
    path("", index, name="home"),
    path("api/density/", live_density, name="live_density"),
]
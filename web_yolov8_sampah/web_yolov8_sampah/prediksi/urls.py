from django.urls import path
from . import views

urlpatterns = [
    path("", views.upload_gambar, name="upload_gambar"),
]
from django.urls import path

from webapp.chat import views

app_name = "chat"
urlpatterns = [
    path("", views.index, name="index"),
    path("reindex/", views.reindex, name="reindex"),
]

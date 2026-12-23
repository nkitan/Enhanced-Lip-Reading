from django.conf import settings
from django.urls import include, path, re_path
from django.contrib import admin

from wagtail.admin import urls as wagtailadmin_urls
from wagtail.core import urls as wagtail_urls
from wagtail.documents import urls as wagtaildocs_urls

from search import views as search_views
from cam_app import views as live, camera
from cam_app2 import views as upload
from lip_reader_ai import prediction
from lip_reader_core import safe_resolve_child
from django.http import StreamingHttpResponse, HttpResponse, JsonResponse
from django.conf import settings
from django.conf.urls.static import static
from pathlib import Path
import json

BASE_DIR = Path(settings.BASE_DIR)
deviceCamera = camera.VideoCamera()


def get_word_list(request, wordsListFileName):
    try:
        path = safe_resolve_child(BASE_DIR / 'lip_reader_ai' / 'labels', wordsListFileName)
    except ValueError as exc:
        return JsonResponse({'error': str(exc)}, status=400)
    if not path.is_file():
        return JsonResponse({'error': 'word list not found'}, status=404)
    return HttpResponse(path.read_text())


urlpatterns = [
    path('django-admin/', admin.site.urls),
    path('admin/', include(wagtailadmin_urls)),
    path('documents/', include(wagtaildocs_urls)),
    path('search/', search_views.search, name='search'),
    path('scanner_video/', live.ScannerVideoView.as_view(), name='scanner_video'),
    path('img/', upload.ImageView.as_view(), name='img'),
    path('no_video/', live.NoVideoView.as_view(), name='no_video'),
    path('stop_recording/', lambda r: HttpResponse(deviceCamera.stop_rec()), name='stop_recording'),
    path('start_recording/', lambda r: HttpResponse(deviceCamera.start_rec()), name='start_recording'),
    path('camera_feed/', lambda r: StreamingHttpResponse(camera.generate_frames(deviceCamera),content_type='multipart/x-mixed-replace; boundary=frame;')),
    path('get_model_info', lambda r: HttpResponse(json.dumps(Path('lip_reader_ai/models/model_config.json').read_text()))),
    path('take_snippet/', lambda r: HttpResponse(deviceCamera.createVideoSnippet()), name='take_snippet'),

    re_path(r'^get_word_list/(?P<wordsListFileName>[0-9A-Za-z._-]+)$', get_word_list, name='get_word_list'),
    re_path(r'^predict_video/(?P<puType>[0-9])/(?P<numClasses>[0-9]+)/(?P<modelPath>[0-9A-Za-z\._-]+)/(?P<configPath>[0-9A-Za-z\._-]+)/(?P<wordListPath>[0-9A-Za-z\._-]+)/(?P<videoPath>[0-9A-Za-z\.\/_-]+)/$', lambda r, puType, numClasses, modelPath, configPath, wordListPath, videoPath: prediction.getPrediction(r, puType, numClasses, modelPath, configPath, wordListPath, videoPath), name='predict_video'),
    path('', include(wagtail_urls))
]

if settings.DEBUG:
    from django.conf.urls.static import static
    from django.contrib.staticfiles.urls import staticfiles_urlpatterns

    # Serve static and media files from development server
    urlpatterns += staticfiles_urlpatterns()
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

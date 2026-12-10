import re

from django.http import FileResponse, Http404, HttpResponse
from django.views.decorators.http import require_safe

from recognition.compare import get_signasl_reference_video_path


@require_safe
def reference_video(request, sign):
    path = get_signasl_reference_video_path(sign)
    if path is None or path.suffix != ".mp4":
        raise Http404

    size = path.stat().st_size
    headers = {"Accept-Ranges": "bytes", "Content-Length": str(size)}
    if request.method == "HEAD":
        return HttpResponse(headers=headers, content_type="video/mp4")

    # Native players and Safari request individual byte ranges when loading or seeking.
    match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", request.headers.get("Range", ""))
    if match and any(match.groups()):
        first, last = match.groups()
        start = int(first) if first else max(0, size - int(last))
        end = min(int(last), size - 1) if first and last else size - 1
        if start > end:
            return HttpResponse(status=416, headers={"Content-Range": f"bytes */{size}"})
        headers.update({"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(end - start + 1)})
        with path.open("rb") as clip:
            clip.seek(start)
            return HttpResponse(clip.read(end - start + 1), status=206, content_type="video/mp4", headers=headers)

    return FileResponse(path.open("rb"), content_type="video/mp4", headers=headers)

set "filename=%~n1"
ffmpeg -i %1 -c copy "%filename%.mp4"

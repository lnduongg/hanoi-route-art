"""Optional source-audio mux; the verified silent video is never overwritten."""
from pathlib import Path
import subprocess
import shutil


def mux_audio(preview,source,start,duration):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is not on PATH")
    preview,source = Path(preview),Path(source)
    output = preview.with_name("preview_audio.mp4")
    temporary = output.with_name("preview_audio.tmp.mp4")
    temporary.unlink(missing_ok=True)
    try:
        subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-y",
                        "-i",str(preview),"-ss",str(start),"-i",str(source),
                        "-map","0:v:0","-map","1:a:0","-c:v","copy",
                        "-c:a","aac","-t",str(duration),"-movflags","+faststart",
                        str(temporary)],check=True)
        if not temporary.is_file() or temporary.stat().st_size==0:
            raise RuntimeError("Audio mux did not create an output")
        temporary.replace(output)
        return output
    finally:
        temporary.unlink(missing_ok=True)

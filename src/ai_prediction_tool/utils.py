import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import typer
from rich.progress import Progress

logger = logging.getLogger(__name__)


def ensure_model(filename: str, url: str) -> Path:
    model_path = Path("models") / filename
    if model_path.is_file():
        return model_path

    logger.info("Downloading %s", filename)
    try:
        model_path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=model_path.parent) as temp_dir:
            download_path = Path(temp_dir) / filename
            with httpx.stream("GET", url, follow_redirects=True) as response:
                response.raise_for_status()
                length = response.headers.get("content-length")
                total = int(length) if length else None

                with Progress() as progress:
                    task = progress.add_task("Downloading...", total=total)
                    with download_path.open("wb") as download:
                        for chunk in response.iter_bytes():
                            download.write(chunk)
                            progress.update(task, completed=response.num_bytes_downloaded)
            download_path.replace(model_path)
    except (httpx.HTTPError, OSError) as exc:
        typer.echo(f"Could not download {filename}: {exc}", err=True)
        raise typer.Exit(1) from exc

    return model_path

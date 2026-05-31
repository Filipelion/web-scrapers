import os
import re
import io
import logging
import asyncio
import aiohttp
from PIL import Image, PngImagePlugin
import piexif

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Configurações de retry
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0  # segundos base para backoff exponencial


class TwitterArchiveScraper:
    def __init__(
            self,
            username: str,
            limit: int = 0,
            concurrency: int = 5,
            output_dir: str = 'fotos_salvas',
    ):
        self.username = username
        self.limit = limit
        self.output_dir = output_dir

        # Semáforos separados para evitar deadlock
        self.fetch_semaphore = asyncio.Semaphore(concurrency)
        self.download_semaphore = asyncio.Semaphore(concurrency)

        # Lock para proteger o set compartilhado contra race condition
        self._lock = asyncio.Lock()
        self.downloaded_bases: set[str] = set()

        self.headers = {
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/114.0.0.0 Safari/537.36'
            )
        }

        # REGEX ATUALIZADA:
        # 1. Busca estritamente dentro da tag <meta property="og:image"> para garantir
        #    que a imagem pertence ao autor do tweet.
        # 2. Exige estritamente que a URL termine com :large.
        self.img_pattern = re.compile(
            r'<meta\s+property="og:image"\s+content="(?P<full_url>https?://web\.archive\.org/web/\d+(?:im_)?/https?://pbs\.twimg\.com/media/(?P<base_name>[a-zA-Z0-9_\-]+\.(?:jpg|png|jpeg|webp)):large)"'
        )

        os.makedirs(self.output_dir, exist_ok=True)

    async def _fetch(
            self,
            session: aiohttp.ClientSession,
            url: str,
            *,
            as_bytes: bool = False,
    ) -> str | bytes | None:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                async with session.get(url, headers=self.headers) as response:
                    if response.status == 200:
                        return await response.read() if as_bytes else await response.text()
                    if response.status in (429, 503):
                        wait = RETRY_BACKOFF ** attempt
                        logger.warning(
                            f"Status {response.status} em {url} — aguardando {wait:.0f}s "
                            f"(tentativa {attempt}/{MAX_RETRIES})"
                        )
                        await asyncio.sleep(wait)
                    else:
                        logger.warning(f"Status inesperado {response.status} para {url}")
                        return None
            except aiohttp.ClientError as exc:
                wait = RETRY_BACKOFF ** attempt
                logger.warning(
                    f"Erro de rede em {url}: {exc} — aguardando {wait:.0f}s "
                    f"(tentativa {attempt}/{MAX_RETRIES})"
                )
                await asyncio.sleep(wait)
        logger.error(f"Desistindo após {MAX_RETRIES} tentativas: {url}")
        return None

    async def get_archived_tweet_links(
            self, session: aiohttp.ClientSession
    ) -> list[str]:
        logger.info(f"Buscando links arquivados para @{self.username}...")

        cdx_url = (
            f"https://web.archive.org/cdx/search/cdx"
            f"?url=twitter.com/{self.username}/status/*"
            f"&output=json&fl=timestamp,original,statuscode"
            f"&filter=statuscode:200&collapse=urlkey"
        )

        text = await self._fetch(session, cdx_url)
        if not text:
            return []

        import json
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            logger.error(f"Resposta CDX inválida: {exc}")
            return []

        if len(data) <= 1:
            logger.info("Nenhum snapshot encontrado.")
            return []

        snapshots = [
            f"https://web.archive.org/web/{row[0]}/{row[1]}"
            for row in data[1:]
        ]

        if self.limit > 0:
            snapshots = snapshots[:self.limit]

        logger.info(f"{len(snapshots)} snapshot(s) encontrado(s).")
        return snapshots

    async def extract_images_from_tweet(
            self, session: aiohttp.ClientSession, archive_url: str
    ) -> None:
        async with self.fetch_semaphore:
            html = await self._fetch(session, archive_url)

        if not html:
            return

        # A regex já garante que só vai pegar imagens "og:image" terminadas em :large.
        # Portanto, não precisamos mais agrupar e decidir versões.
        for match in self.img_pattern.finditer(html):
            full_url = match.group('full_url')
            base_name = match.group('base_name')

            async with self._lock:
                if base_name in self.downloaded_bases:
                    continue
                self.downloaded_bases.add(base_name)

            # Dispara o download imediatamente ao encontrar o link validado
            await self.download_image(session, full_url, archive_url, base_name)

    async def download_image(
            self,
            session: aiohttp.ClientSession,
            target_url: str,
            source_tweet_url: str,
            filename: str,
    ) -> None:
        filepath = os.path.join(self.output_dir, filename)

        if os.path.exists(filepath):
            return

        async with self.download_semaphore:
            image_bytes = await self._fetch(session, target_url, as_bytes=True)

        if not image_bytes:
            return

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            self._save_with_metadata,
            image_bytes,
            filepath,
            source_tweet_url,
        )
        logger.info(f"Salvo [LARGE]: {filename}")

    def _save_with_metadata(
            self,
            image_bytes: bytes,
            filepath: str,
            source_tweet_url: str,
    ) -> None:
        try:
            image = Image.open(io.BytesIO(image_bytes))
            fmt = image.format

            if fmt == 'PNG':
                meta = PngImagePlugin.PngInfo()
                meta.add_text('SourceTweet', source_tweet_url)
                image.save(filepath, 'PNG', pnginfo=meta)

            elif fmt in ('JPEG', 'WEBP'):
                try:
                    exif_dict = piexif.load(image.info.get('exif', b''))
                except Exception:
                    exif_dict = {'0th': {}, 'Exif': {}, 'GPS': {}, '1st': {}, 'thumbnail': None}

                exif_dict['0th'][piexif.ImageIFD.ImageDescription] = (
                    source_tweet_url.encode('utf-8')
                )
                image.save(filepath, fmt, exif=piexif.dump(exif_dict))

            else:
                image.save(filepath)

        except Exception as exc:
            logger.warning(f"Falha ao salvar com metadata ({filepath}): {exc} — salvando binário puro.")
            with open(filepath, 'wb') as f:
                f.write(image_bytes)

    async def run(self) -> None:
        timeout = aiohttp.ClientTimeout(total=60, connect=15)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            tweet_links = await self.get_archived_tweet_links(session)

            if not tweet_links:
                logger.info("Nenhum link encontrado. Encerrando.")
                return

            tasks = [
                self.extract_images_from_tweet(session, url)
                for url in tweet_links
            ]
            await asyncio.gather(*tasks, return_exceptions=True)
            logger.info("Scraping finalizado com sucesso!")


if __name__ == '__main__':
    USERNAME = 'Minimaldex'

    # 0 = Baixa todos. Qualquer outro número = Limite para testes.
    LIMIT = 0

    scraper = TwitterArchiveScraper(
        username=USERNAME,
        limit=LIMIT,
        concurrency=8,
        output_dir='fotos_salvas',
    )

    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    asyncio.run(scraper.run())

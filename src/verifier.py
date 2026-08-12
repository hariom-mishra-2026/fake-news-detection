import os
import re
import requests
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(
    dotenv_path=ENV_FILE,
    override=True
)


def make_queries(text):

    text = str(text)

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    words = text.split()

    queries = []

    if len(words) >= 5:
        queries.append(" ".join(words[:5]))

    if len(words) >= 10:
        queries.append(" ".join(words[:10]))

    if len(words) >= 15:
        queries.append(" ".join(words[:15]))

    if not queries and words:
        queries.append(" ".join(words))

    return list(dict.fromkeys(queries))


def verify_news(news_text):

    load_dotenv(
        dotenv_path=ENV_FILE,
        override=True
    )

    api_key = os.getenv(
        "GNEWS_API_KEY"
    )

    if api_key:
        api_key = (
            api_key
            .strip()
            .strip('"')
            .strip("'")
        )

    if not api_key:
        return {
            "status": "ERROR",
            "message": "GNews API key not found.",
            "sources": []
        }

    queries = make_queries(news_text)

    if not queries:
        return {
            "status": "NO RESULTS",
            "message": "Could not create search query.",
            "sources": []
        }

    url = "https://gnews.io/api/v4/search"

    all_articles = []
    last_error = None

    try:

        for query in queries:

            params = {
                "q": query,
                "lang": "en",
                "max": 5,
                "apikey": api_key
            }

            response = requests.get(
                url,
                params=params,
                timeout=15
            )

            if response.status_code != 200:
                last_error = (
                    f"GNews API error "
                    f"{response.status_code}: "
                    f"{response.text}"
                )
                continue

            data = response.json()

            articles = data.get(
                "articles",
                []
            )

            all_articles.extend(
                articles
            )

            if len(all_articles) >= 5:
                break

        # Remove duplicate articles
        unique_articles = {}

        for article in all_articles:

            article_url = article.get(
                "url",
                ""
            )

            if article_url:
                unique_articles[
                    article_url
                ] = article

        articles = list(
            unique_articles.values()
        )[:5]

        sources = []

        for article in articles:

            source_info = article.get(
                "source",
                {}
            )

            sources.append({
                "title": article.get(
                    "title",
                    "No title"
                ),

                "source": source_info.get(
                    "name",
                    "Unknown"
                ),

                "url": article.get(
                    "url",
                    ""
                ),

                "description": article.get(
                    "description",
                    ""
                )
            })

        if not sources:

            if last_error:
                return {
                    "status": "ERROR",
                    "message": last_error,
                    "sources": []
                }

            return {
                "status": "NO RESULTS",
                "message": (
                    "No matching news articles "
                    "were found."
                ),
                "sources": []
            }

        return {
            "status": "FOUND",
            "message": (
                f"{len(sources)} related news "
                "articles found."
            ),
            "sources": sources
        }

    except requests.exceptions.RequestException as e:

        return {
            "status": "ERROR",
            "message": str(e),
            "sources": []
        }

    except Exception as e:

        return {
            "status": "ERROR",
            "message": str(e),
            "sources": []
        }
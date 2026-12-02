from pydantic import BaseModel, Field


class Article(BaseModel):
    headline: str
    summary: str | None = None
    date: str | None = None
    company: str | None = Field(None, description="Ticker, e.g. TCS. Auto-detected from text if omitted.")


class AnalyzeRequest(BaseModel):
    articles: list[Article]
    ticker: str | None = None


class TextsRequest(BaseModel):
    texts: list[str]

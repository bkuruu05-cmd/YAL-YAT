import os
import requests
from dotenv import load_dotenv

load_dotenv()


class EpiasAPI:

    def __init__(self):
        self.username = os.getenv("EPIAS_USERNAME")
        self.password = os.getenv("EPIAS_PASSWORD")

        if not self.username or not self.password:
            raise ValueError(
                "EPIAS_USERNAME veya EPIAS_PASSWORD bulunamadı."
            )

        self.tgt = None

        self.base_url = (
            "https://seffaflik.epias.com.tr/electricity-service"
        )

    # ---------------------------------------------------------
    # AUTHENTICATION
    # ---------------------------------------------------------

    def get_tgt(self):
        url = "https://giris.epias.com.tr/cas/v1/tickets"

        payload = {
            "username": self.username,
            "password": self.password
        }

        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "text/plain"
        }

        response = requests.post(
            url,
            data=payload,
            headers=headers,
            timeout=60
        )

        response.raise_for_status()

        self.tgt = response.text.strip()

        return self.tgt

    def _headers(self):
        if self.tgt is None:
            self.get_tgt()

        return {
            "TGT": self.tgt,
            "Content-Type": "application/json",
            "Accept": "application/json"
        }

    # ---------------------------------------------------------
    # GENERIC POST
    # ---------------------------------------------------------

    def _post(self, endpoint, payload):
        url = f"{self.base_url}{endpoint}"

        response = requests.post(
            url,
            json=payload,
            headers=self._headers(),
            timeout=120
        )

        # TGT süresi dolmuşsa bir kez yenile
        if response.status_code == 401:
            self.get_tgt()

            response = requests.post(
                url,
                json=payload,
                headers=self._headers(),
                timeout=120
            )

        response.raise_for_status()

        return response.json()

    # ---------------------------------------------------------
    # SYSTEM DIRECTION
    # ---------------------------------------------------------

    def get_system_direction(self, start_date, end_date):
        payload = {
            "startDate": start_date,
            "endDate": end_date
        }

        return self._post(
            "/v1/markets/bpm/data/system-direction",
            payload
        )

    # ---------------------------------------------------------
    # PTF
    # ---------------------------------------------------------

    def get_ptf(self, start_date, end_date):
        payload = {
            "startDate": start_date,
            "endDate": end_date
        }

        return self._post(
            "/v1/markets/dam/data/mcp",
            payload
        )

    # ---------------------------------------------------------
    # SMF
    # ---------------------------------------------------------

    def get_smf(self, start_date, end_date):
        payload = {
            "startDate": start_date,
            "endDate": end_date
        }

        return self._post(
            "/v1/markets/bpm/data/system-marginal-price",
            payload
        )

    # ---------------------------------------------------------
    # KGÜP
    # ---------------------------------------------------------

    def get_kgup(self, start_date, end_date, region="TR1"):
        payload = {
            "startDate": start_date,
            "endDate": end_date,
            "region": region
        }

        return self._post(
            "/v1/generation/data/dpp",
            payload
        )

    # ---------------------------------------------------------
    # LOAD FORECAST
    # ---------------------------------------------------------

    def get_load_forecast(self, start_date, end_date):
        payload = {
            "startDate": start_date,
            "endDate": end_date
        }

        return self._post(
            "/v1/consumption/data/load-estimation-plan",
            payload
        )

    # ---------------------------------------------------------
    # REALIZED GENERATION
    # ---------------------------------------------------------

    def get_realtime_generation(self, start_date, end_date):
        payload = {
            "startDate": start_date,
            "endDate": end_date
        }

        return self._post(
            "/v1/generation/data/realtime-generation",
            payload
        )
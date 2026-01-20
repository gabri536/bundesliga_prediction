import requests

class OpenLigaDB():

    starting_season = "2002"
    url = "https://api.openligadb.de"

    def __init__(self, league: str):
        self.league = league
        pass

    def get_season(self, season: str):

        call = "getmatchdata"
        url = self.url + "/" + call + "/" + self.league + "/" + season
        response = requests.get(url).json()

        return response

    def get_all_seasons(self, current_season):
        all_seasons = {}
        for i in range(self.starting_season, current_season):
            season = self.get_season(str(i))
            all_seasons[i] = season

        return all_seasons

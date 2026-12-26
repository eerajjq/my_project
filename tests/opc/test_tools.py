import json
from dotenv import load_dotenv
from opc.tools import lookup_hotels

hotels = lookup_hotels("Kyoto", 250)
print(json.dumps(hotels, indent=2))
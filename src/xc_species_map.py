"""Common name (matches data/raw_audio/ folder names) -> scientific (genus, species).

Querying Xeno-canto by scientific name (gen:/sp: tags) avoids ambiguity from common-name
spelling variants (e.g. our "Stellar's Jay" folder is a misspelling of "Steller's Jay").
"""

SPECIES_SCIENTIFIC = {
    "American Crow": ("Corvus", "brachyrhynchos"),
    "American Robin": ("Turdus", "migratorius"),
    "Anna's Hummingbird": ("Calypte", "anna"),
    "Bewick's Wren": ("Thryomanes", "bewickii"),
    "Brewer's Blackbird": ("Euphagus", "cyanocephalus"),
    "Bushtit": ("Psaltriparus", "minimus"),
    "California Quail": ("Callipepla", "californica"),
    "Dark-eyed Junco": ("Junco", "hyemalis"),
    "Golden-crowned Sparrow": ("Zonotrichia", "atricapilla"),
    "House Finch": ("Haemorhous", "mexicanus"),
    "Mourning Dove": ("Zenaida", "macroura"),
    "Red-shouldered Hawk": ("Buteo", "lineatus"),
    "Red-tailed Hawk": ("Buteo", "jamaicensis"),
    "Song Sparrow": ("Melospiza", "melodia"),
    "Stellar's Jay": ("Cyanocitta", "stelleri"),  # folder name misspells "Steller's Jay"
    "White-crowned Sparrow": ("Zonotrichia", "leucophrys"),
    "Yellow-rumped Warbler": ("Setophaga", "coronata"),

    # --- 20-species expansion (no curated raw_audio/ baseline; XC-only) ---
    # Backyard/urban
    "Black Phoebe": ("Sayornis", "nigricans"),
    "Northern Mockingbird": ("Mimus", "polyglottos"),
    "European Starling": ("Sturnus", "vulgaris"),
    "Spotted Towhee": ("Pipilo", "maculatus"),
    "California Towhee": ("Melozone", "crissalis"),
    "Lesser Goldfinch": ("Spinus", "psaltria"),
    "Chestnut-backed Chickadee": ("Poecile", "rufescens"),
    "Wrentit": ("Chamaea", "fasciata"),
    "Common Raven": ("Corvus", "corax"),
    "Rock Pigeon": ("Columba", "livia"),
    # Shoreline/water
    "Great Blue Heron": ("Ardea", "herodias"),
    "Snowy Egret": ("Egretta", "thula"),
    "Canada Goose": ("Branta", "canadensis"),
    "Mallard": ("Anas", "platyrhynchos"),
    "Western Gull": ("Larus", "occidentalis"),
    "Pied-billed Grebe": ("Podilymbus", "podiceps"),  # replaces Double-crested Cormorant (zero XC recordings at any quality)
    # Raptors/owls
    "Cooper's Hawk": ("Accipiter", "cooperii"),
    "American Kestrel": ("Falco", "sparverius"),
    "Great Horned Owl": ("Bubo", "virginianus"),
    "Osprey": ("Pandion", "haliaetus"),
    # SF-specific: the naturalized "Wild Parrots of Telegraph Hill" flock
    "Cherry-headed Conure": ("Psittacara", "erythrogenys"),
}

EXPANSION_SPECIES = [
    "Black Phoebe", "Northern Mockingbird", "European Starling", "Spotted Towhee",
    "California Towhee", "Lesser Goldfinch", "Chestnut-backed Chickadee", "Wrentit",
    "Common Raven", "Rock Pigeon", "Great Blue Heron", "Snowy Egret", "Canada Goose",
    "Mallard", "Western Gull", "Pied-billed Grebe", "Cooper's Hawk",
    "American Kestrel", "Great Horned Owl", "Osprey", "Cherry-headed Conure",
]

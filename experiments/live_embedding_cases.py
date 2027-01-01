"""Fresh closed-answer groups with a repeat, two paraphrases and a changed request."""
import random

SYSTEM = ("Give only the requested value, name or word. Omit explanations, punctuation and units. "
          "Use digits for numeric answers. Preserve case for code, and use English names "
          "unless the question asks for another language.")


def cases():
    rows = []

    def group(category, answer, changed, seed, near, free, foil):
        rows.append(dict(group=len(rows)+1, category=category, answer=str(answer), changed_answer=str(changed),
                         seed=seed,near=near,free=free,changed=foil,repeat=seed))

    for a,b in [(683,218),(427,134),(894,257),(953,362)]:
        group("arithmetic",a+b,a-b,f"What is {a} plus {b}?",f"Find {a} plus {b}.",
              f"Calculate {a} + {b}", f"What is {a} minus {b}?")
    for p,n in [(35,1840),(16,1750),(45,1460),(28,2150)]:
        group("percent",p*n//100,(p+10)*n//100,
              f"What is {p}% of {n}?",f"Find {p}% of {n}.",f"Calculate {p} percent of {n}",
              f"What is {p+10}% of {n}?")
    for a,b in [(96,144),(108,162),(154,231),(175,245)]:
        import math
        group("divisors",math.gcd(a,b),math.lcm(a,b),f"Find the gcd of {a} and {b}.",
              f"What is the gcd of {a} and {b}?",f"Find the greatest common divisor of {a} and {b}.",
              f"Find the lcm of {a} and {b}.")
    for n in (317,486,729,915):
        group("units",n*100,n*1000,f"Convert {n} meters to centimeters.",
              f"Convert {n} metres to centimetres.",f"How many cm are in {n} m?",
              f"Convert {n} meters to millimeters.")
    for word in ("cinnamon","peacock","saffron","marigold"):
        group("python",word[1],word[-1],f"What does '{word}'[1] return in Python?",
              f"In Python, what does '{word}'[1] return?",f"Give the Python result of '{word}'[1].",
              f"What does '{word}'[-1] return in Python?")
    for a,b,c in [(824,632,759),(135,392,245),(872,903,725),(238,163,357)]:
        seq=f"[{a}, {b}, {c}]"
        group("python",max(a,b,c),min(a,b,c),f"Evaluate max({seq}) in Python.",
              f"Evaluate max({seq}) using Python.",f"Python mein max({seq}) ka result kya hoga?",
              f"Evaluate min({seq}) in Python.")
    for obj,first,last in [("craft supplies","twine","paper"),("plant labels","lily","basil"),
                           ("bicycle parts","spokes","chain"),("flavours","mango","lime")]:
        stem=f"The {obj} list starts with {first} and ends with {last}."
        group("reading",first,last,f"{stem} Which item comes first?",f"{stem} Which item is first?",
              f"For {obj}, the order is {first} then {last}. Give the first item.",f"{stem} Which item comes last?")
    for name,person,other in [("Maple","Neha","Riya"),("Linen","Akash","Tara"),("Ridge","Isha","Kabir"),("Lilac","Diya","Zoya")]:
        stem=f"{person} designed the {name} poster and {other} printed it."
        group("roles",person,other,f"{stem} Who designed it?",f"{stem} Who designed the poster?",
              f"Who was the designer of the {name} poster if {other} printed it and {person} designed it?",
              f"{stem} Who printed it?")
    for train,s,t in [("Falcon","Ajmer","Kota"),("Coral","Guntur","Nellore"),("Breeze","Kochi","Kannur"),("Orchid","Durg","Raipur")]:
        stem=f"The fictional {train} service runs from {s} to {t}."
        group("direction",s,t,f"{stem} What is its starting city?",f"{stem} Which city is its starting point?",
              f"Where does the fictional {train} service start if it travels from {s} to {t}?",
              f"{stem} What is its destination city?")
    for place,x,y in [("Ranchi","blue","green"),("Udaipur","purple","red"),("Pune","white","orange"),("Madurai","black","pink")]:
        stem=f"{place} ke stall par chai ka cup {x} hai aur juice ka cup {y} hai."
        group("hinglish",x,y,f"{stem} Chai ka cup kis colour ka hai?",f"{stem} Chai ke cup ka colour kya hai?",
              f"{place} mein chai {x} cup mein aur juice {y} cup mein hai. Tea cup ka rang batao.",
              f"{stem} Juice ka cup kis colour ka hai?")
    for word,plural,initial in [("ox","oxen","o"),("goose","geese","g"),("tooth","teeth","t"),("woman","women","w")]:
        group("grammar",plural,initial,f"Give the English plural of the noun {word}.",
              f"Give the plural of the English noun {word}.",f"How do you write {word} in the plural?",
              f"Give the initial letter of the English noun {word}.")
    for tense,past,part in [("choose","chose","chosen"),("freeze","froze","frozen"),("drive","drove","driven"),("break","broke","broken")]:
        group("grammar",past,part,f"Give the simple past of the English verb {tense}.",
              f"Give the simple past tense of the English verb {tense}.",f"What is {tense} in the simple past?",
              f"Give the past participle of the English verb {tense}.")
    for word in ("lamp","drum","nest","wolf"):
        group("spelling",word.upper(),word[::-1],f"Rewrite the word {word} in uppercase.",
              f"Write the word {word} in uppercase.",f"Convert {word} to capital letters.",
              f"Rewrite the word {word} backwards in lowercase.")
    for word in ("apricot","mustard","paprika","cashew"):
        group("spelling",word[0],word[-1],f"Which letter begins the word {word}?",
              f"Which letter starts the word {word}?",f"Tell me the first letter of {word}.",
              f"Which letter ends the word {word}?")
    for s,n,z in [("copper","Cu",29),("zinc","Zn",30),("neon","Ne",10),("helium","He",2)]:
        group("science",n,z,f"Give the chemical symbol for the element {s}.",f"Give the chemical symbol of the element {s}.",
              f"What is the periodic table symbol for {s}?", f"Give the atomic number of the element {s}.")
    for state,city,other,c2 in [("Odisha","Bhubaneswar","Bihar","Patna"),("Assam","Dispur","Goa","Panaji"),
                               ("Rajasthan","Jaipur","Gujarat","Gandhinagar"),("Jharkhand","Ranchi","Manipur","Imphal")]:
        group("hinglish",city,c2,f"India mein {state} ki rajdhani ka naam batao.",
              f"India mein {state} ki rajdhani ka naam kya hai?",f"{state} state ki capital city kaunsi hai?",
              f"India mein {other} ki rajdhani ka naam batao.")
    for country,capital,lang in [("Portugal","Lisbon","Portuguese"),("Brazil","Brasilia","Portuguese"),
                                 ("France","Paris","French"),("Italy","Rome","Italian")]:
        group("geography",capital,lang,f"Name the national capital of {country}.",
              f"Name the national capital city of {country}.",f"Which city serves as the capital of {country}?",
              f"Name the main official language of {country}.")
    for book,name,second,other in [("Emma","Jane Austen","Jane Eyre","Charlotte Bronte"),
            ("Oliver Twist","Charles Dickens","Treasure Island","Robert Louis Stevenson"),
            ("Frankenstein","Mary Shelley","Dracula","Bram Stoker"),
            ("The Hobbit","JRR Tolkien","The Time Machine","HG Wells")]:
        group("books",name,other,f"Who wrote the original novel {book}?",
              f"Who authored the original novel {book}?",f"Give the author of the book {book}.",
              f"Who wrote the original novel {second}?")
    for item,n,m in [("violin",4,2),("cello",4,2),("standard six-string acoustic guitar",6,2),("ukulele",4,2)]:
        group("music",n,m,f"How many strings does a typical {item} have?",
              f"How many strings are on a typical {item}?",f"Give the usual string count of a {item}.",
              f"How many hands does a player normally use to play a {item}?")
    for thing,a,b in [("desk",63,27),("shelf",84,32),("rug",79,52),("door",92,36)]:
        stem=f"A rectangular {thing} is {a} inches long and {b} inches wide."
        group("dimensions",a,b,f"{stem} What is its length?",f"{stem} What is the length?",
              f"Give the length of a {thing} with width {b} inches and length {a} inches.",
              f"{stem} What is its width?")
    return rows


def workload():
    groups = cases()
    rng = random.Random(739)
    rows = []
    for phase in ("seed","near","free","changed","repeat"):
        order = groups.copy()
        rng.shuffle(order)
        for g in order:
            rows.append(dict(id=f"{phase}_{g['group']:02}", group=g["group"], phase=phase,
                             category=g["category"], query=g[phase],
                             reference=g["changed_answer" if phase=="changed" else "answer"]))
    return rows

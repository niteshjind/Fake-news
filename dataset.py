"""Curated, balanced dataset of real and fake news examples across domains and writing styles."""

from typing import List, Tuple

# Label convention: 1 = Real News, 0 = Fake News
TRAINING_DATA: List[Tuple[str, int]] = [
    # =========================================================================
    # REAL NEWS (1) - Wire-style, factual, multi-domain, headlines & articles
    # =========================================================================
    # Politics & Government
    (
        "Government officials announced a new public transportation policy after a series of "
        "meetings with regional transit authorities. The plan allocates $1.4 billion over five "
        "years to upgrade commuter rail lines and expand electric bus routes.",
        1,
    ),
    (
        "Lawmakers approved the annual municipal infrastructure budget on Thursday by a 64-to-31 "
        "margin, clearing the way for road resurfacing and water-main replacements scheduled to "
        "begin in the second quarter.",
        1,
    ),
    (
        "Officials confirmed that final election results would be certified after absentee and "
        "provisional ballots were counted and audited by county election boards.",
        1,
    ),
    (
        "The ministry of foreign affairs said trade representatives from both countries will "
        "meet in Geneva next week to review tariff schedules and customs procedures.",
        1,
    ),
    (
        "The transport department announced that highway expansion construction will proceed "
        "following the completion of an independent environmental impact assessment.",
        1,
    ),
    (
        "City council members voted to extend library operating hours on weekends after a "
        "review of neighborhood usage data showed a 18 percent increase in evening visits.",
        1,
    ),
    (
        "A parliamentary committee released a 140-page oversight report examining procurement "
        "delays in public hospital construction and recommended stricter vendor milestones.",
        1,
    ),
    (
        "The federal aviation agency issued updated maintenance inspection directives for "
        "commercial narrow-body aircraft after routine checks uncovered sensor wear.",
        1,
    ),
    (
        "Election monitors reported steady voter turnout across polling stations, noting minor "
        "delays at two urban precincts due to ballot printer malfunctions.",
        1,
    ),
    (
        "The energy regulator approved a seasonal adjustment to wholesale electricity caps, "
        "citing lower natural gas storage costs compared with the previous winter.",
        1,
    ),
    (
        "Municipal officials opened three temporary cooling centers across the metropolitan area "
        "as daytime temperatures were forecast to exceed 38 degrees Celsius through Sunday.",
        1,
    ),
    (
        "Defense officials stated that the joint maritime search-and-rescue exercise concluded "
        "on schedule without incident in international waters.",
        1,
    ),

    # Economy, Finance & Business
    (
        "The central bank announced on Wednesday that benchmark interest rates would remain "
        "unchanged at 4.25 percent following its two-day monetary policy meeting.",
        1,
    ),
    (
        "A national economic report showed that consumer price inflation eased to 2.6 percent "
        "year over year during the latest quarter, driven by moderating energy costs.",
        1,
    ),
    (
        "The technology company reported third-quarter revenue of $8.2 billion on Monday, "
        "matching analyst forecasts while projecting modest cloud division growth next quarter.",
        1,
    ),
    (
        "Labor department figures released Friday indicated that nonfarm payrolls rose by "
        "142,000 jobs last month, while the unemployment rate held steady at 4.1 percent.",
        1,
    ),
    (
        "Shares of the automaker declined 3.4 percent in morning trading after the company "
        "disclosed supply chain bottlenecks affecting battery module deliveries.",
        1,
    ),
    (
        "The retail chain announced plans to close 14 underperforming stores over the next "
        "fiscal year while investing in regional distribution automation.",
        1,
    ),
    (
        "Quarterly filings showed that commercial bank lending to small businesses grew 2.1 "
        "percent compared with the prior three-month period.",
        1,
    ),
    (
        "The semiconductor manufacturer confirmed it will build a packaging facility near "
        "Phoenix, creating an estimated 1,200 engineering and technician positions by 2028.",
        1,
    ),
    (
        "Global shipping rates along major Asia-to-Europe container routes stabilized this week "
        "as port congestion eased following the end of seasonal peak shipments.",
        1,
    ),
    (
        "The agricultural cooperative reported that autumn wheat harvests finished ahead of the "
        "five-year average, aided by dry weather across the central plains.",
        1,
    ),
    (
        "Consumer credit card delinquency rates edged up slightly in the second quarter, "
        "according to data published by the Federal Reserve Bank.",
        1,
    ),
    (
        "The airline said it would add four daily domestic flights starting in November after "
        "taking delivery of two leased regional jets.",
        1,
    ),

    # Science, Health & Climate
    (
        "Scientists published a peer-reviewed study examining the long-term effects of ocean "
        "warming on coral reef recovery across 18 Pacific monitoring sites.",
        1,
    ),
    (
        "Researchers at the university medical center released Phase 2 clinical trial data in "
        "The Lancet, noting that larger Phase 3 trials are required to confirm efficacy.",
        1,
    ),
    (
        "The health ministry confirmed that public hospitals will receive an additional $320 "
        "million in operating funds during the upcoming financial year.",
        1,
    ),
    (
        "A decade-long cohort study involving 45,000 adults found an association between regular "
        "moderate aerobic exercise and lower cardiovascular hospitalization rates.",
        1,
    ),
    (
        "The space agency successfully launched the weather monitoring satellite from its "
        "coastal facility at 06:14 UTC following a 24-hour delay for upper-level wind checks.",
        1,
    ),
    (
        "Meteorologists issued a coastal flood advisory after forecasting 90 millimeters of "
        "rainfall and high tides across northern districts overnight.",
        1,
    ),
    (
        "Public health officials advised residents to boil tap water in three rural neighborhoods "
        "as a precaution while crews repair a ruptured treatment plant valve.",
        1,
    ),
    (
        "Biologists documented a gradual rebound in migratory bird nesting counts along the "
        "estuary following five years of wetland restoration work.",
        1,
    ),
    (
        "Physicists at the national laboratory reported that the upgraded particle detector "
        "completed its calibration run, recording measurements consistent with standard models.",
        1,
    ),
    (
        "The university announced a multi-year research grant focused on grid-scale sodium-ion "
        "battery storage and recyclable cathode materials.",
        1,
    ),
    (
        "Health regulators approved a voluntary recall of 12,000 bottles of blood pressure "
        "tablets after routine stability testing showed lower-than-labeled potency.",
        1,
    ),
    (
        "Astronomers analyzing telescope archives identified three previously uncatalogued "
        "exoplanets orbiting red dwarf stars roughly 110 light-years away.",
        1,
    ),

    # Courts, Crime, Safety & Society (including serious/urgent real events)
    (
        "Police stated that an investigation into the warehouse fire remains ongoing and asked "
        "businesses with security camera footage from Tuesday evening to contact detectives.",
        1,
    ),
    (
        "The appellate court issued a written ruling upholding the lower court's decision on "
        "zoning regulations following three months of oral arguments and briefing.",
        1,
    ),
    (
        "Emergency responders evacuated two apartment blocks after a natural gas leak was "
        "reported near an excavation site; utility crews isolated the main within an hour.",
        1,
    ),
    (
        "A magnitude 5.8 earthquake struck offshore at a depth of 22 kilometers early Tuesday, "
        "prompting brief shaking in coastal towns with no tsunami warning issued.",
        1,
    ),
    (
        "Cybersecurity teams at the regional hospital network restored electronic scheduling "
        "systems after isolating an unauthorized intrusion over the weekend.",
        1,
    ),
    (
        "The education department announced updates to the high school computer science "
        "curriculum that will take effect at the start of the next academic year.",
        1,
    ),
    (
        "Transit workers ratified a new three-year labor contract on Sunday, averting a "
        "scheduled commuter rail strike after mediated negotiations.",
        1,
    ),
    (
        "Firefighters contained 75 percent of the brush fire near the northern ridge by late "
        "afternoon, allowing evacuation warnings for two subdivisions to be lifted.",
        1,
    ),
    (
        "The city museum announced that its renovated natural history wing will reopen to "
        "visitors on May 15 after an 18-month seismic retrofit.",
        1,
    ),
    (
        "Regulators fined the telecommunications provider $4.5 million following an audit that "
        "found billing errors affecting roughly 38,000 residential subscribers.",
        1,
    ),

    # Concise Real Headlines & Varied Short Articles
    ("Central bank holds rates steady amid cooling inflation data.", 1),
    ("University researchers publish findings on urban heat island mitigation.", 1),
    ("Port authority reports 6 percent rise in annual cargo volume.", 1),
    ("Pharmaceutical firm begins Phase 3 trial for seasonal respiratory vaccine.", 1),
    ("Regional rail operator introduces contactless fare payment on commuter lines.", 1),
    ("National weather agency extends heavy rain watch for eastern valleys.", 1),
    ("Court schedules preliminary hearing in antitrust case for September 12.", 1),
    ("Automaker recalls 48,000 SUVs to update braking control software.", 1),
    ("Municipal water utility completes filtration upgrade ahead of summer peak.", 1),
    ("Trade deficit narrows in April as manufacturing exports rebound.", 1),
    ("Study links prolonged urban traffic noise to disrupted sleep patterns.", 1),
    ("Software vendor patches critical vulnerability in enterprise mail server.", 1),
    ("National park service reopens coastal trail after landslide cleanup.", 1),
    ("Agricultural ministry forecasts steady grain reserves through winter.", 1),
    (
        "According to the quarterly census survey, remote work arrangements stabilized at "
        "roughly 24 percent of full-time office roles across major metropolitan regions.",
        1,
    ),
    (
        "Spokespersons for both companies said the proposed merger remains subject to "
        "shareholder approval and antitrust review, with closing expected late next year.",
        1,
    ),
    (
        "The independent auditor's report noted improvements in inventory tracking while "
        "flagging three regional clinics that lacked updated backup generators.",
        1,
    ),
    (
        "Officials from the World Meteorological Organization said El Nino conditions weakened "
        "during the spring, shifting rainfall projections toward neutral seasonal patterns.",
        1,
    ),
    (
        "A new report from the highway safety institute found that automatic emergency braking "
        "reduced rear-end collisions by 43 percent in studied fleet vehicles.",
        1,
    ),
    (
        "Local school districts received state grants to replace diesel school buses with "
        "low-emission models and install depot charging equipment.",
        1,
    ),
    (
        "Analysts noted that bond yields moved modestly higher after treasury auction results "
        "showed steady institutional demand for ten-year notes.",
        1,
    ),
    (
        "Police arrested two suspects in connection with a string of commercial burglaries "
        "following a coordinated three-week surveillance operation.",
        1,
    ),
    (
        "The engineering team confirmed that bridge load testing met safety benchmarks, "
        "allowing two northbound lanes to reopen to passenger traffic Monday morning.",
        1,
    ),
    (
        "An annual literacy assessment showed modest gains among fourth-grade students in "
        "districts that adopted structured phonics instruction two years ago.",
        1,
    ),
    (
        "Power utilities restored service to more than 90 percent of affected households within "
        "18 hours after high winds downed transmission lines across the county.",
        1,
    ),
    (
        "The pharmaceutical regulator updated prescribing guidelines after post-market data "
        "indicated rare liver enzyme elevations in patients taking high doses.",
        1,
    ),
    (
        "Geological survey scientists installed twelve new tiltmeters around the volcanic "
        "caldera to improve real-time monitoring of subtle ground deformation.",
        1,
    ),
    (
        "The city housing agency reported that 640 affordable apartment units completed "
        "construction last year under the municipal bond program.",
        1,
    ),
    (
        "Aviation safety investigators released preliminary findings from the flight data "
        "recorder and said a final report will take twelve to eighteen months.",
        1,
    ),
    (
        "The telecommunications commission voted 3-to-2 to require clearer disclosure of monthly "
        "equipment fees on broadband customer invoices.",
        1,
    ),
    (
        "Marine biologists tagged 19 juvenile sea turtles off the southern coast to track "
        "foraging corridors and seasonal migration depths.",
        1,
    ),
    (
        "The treasury department auctioned $38 billion in 10-year notes at a high yield of "
        "4.18 percent, slightly below last month's benchmark.",
        1,
    ),
    (
        "Hospital administrators reported that emergency room wait times fell by 14 minutes "
        "after expanding rapid-triage staffing during weekend shifts.",
        1,
    ),
    (
        "A bipartisan senate working group introduced legislation aimed at standardizing data "
        "breach notification timelines for critical infrastructure operators.",
        1,
    ),
    (
        "The national archives digitized over 200,000 historical maritime logbooks to help "
        "climate researchers reconstruct 19th-century sea surface winds.",
        1,
    ),
    (
        "Consumer protection officials warned residents about unsolicited text messages "
        "impersonating toll road agencies and urged people to verify balances directly.",
        1,
    ),
    (
        "The regional transit board approved a pilot program offering discounted off-peak "
        "passes for university students and senior citizens.",
        1,
    ),
    (
        "Archaeologists excavating ahead of a rail tunnel project uncovered Roman-era ceramic "
        "kilns and catalogued the artifacts before resuming construction.",
        1,
    ),
    (
        "The software company announced that support for legacy version 11 will conclude in "
        "October, advising enterprise administrators to schedule upgrades.",
        1,
    ),
    (
        "Water resource managers stated that reservoir levels currently stand at 84 percent of "
        "seasonal capacity following above-average mountain snowpack.",
        1,
    ),
    (
        "A federal judge declined to issue an immediate injunction, setting an evidentiary "
        "hearing for next month to review technical compliance records.",
        1,
    ),
    (
        "The national statistics bureau revised first-quarter GDP growth upward from 1.7 "
        "percent to 1.9 percent based on updated wholesale inventory data.",
        1,
    ),
    (
        "Veterinary health officials lifted quarantine restrictions on three poultry farms after "
        "consecutive negative lab tests confirmed no further viral spread.",
        1,
    ),
    (
        "The downtown redevelopment authority selected an architectural consortium to redesign "
        "the waterfront promenade with permeable flood barriers.",
        1,
    ),
    (
        "Researchers testing seawater samples near desalination intakes reported no measurable "
        "elevation in salinity beyond 150 meters from the diffuser pipe.",
        1,
    ),

    # =========================================================================
    # FAKE NEWS (0) - Sensational clickbait AND calm/plausible-sounding fabrications
    # =========================================================================
    # Sensational / Clickbait / Miracle Cures / Viral Scams
    (
        "SHOCKING!!! Scientists reveal that drinking a special warm lemon-salt mixture every "
        "morning can make humans live to 150 years old and reverse aging overnight!!!",
        0,
    ),
    (
        "BREAKING SECRET!!! The government is hiding the real truth about underground cities "
        "from everyone and deleting every post that exposes it!!!",
        0,
    ),
    (
        "You will NEVER believe what happened next after this famous actor discovered a "
        "forbidden ancient cure that hospitals banned!",
        0,
    ),
    (
        "Doctors HATE this one simple kitchen trick that supposedly dissolves every terminal "
        "disease within 48 hours without any medicine!",
        0,
    ),
    (
        "URGENT!!! Forward this warning to everyone you know before authorities shut down the "
        "internet at midnight tonight!!!",
        0,
    ),
    (
        "Scientists are completely baffled after discovering that eating dark chocolate every "
        "hour gives ordinary people telepathic powers!",
        0,
    ),
    (
        "This unbelievable leaked trick can make anyone a millionaire within seven days "
        "without working a single hour, and banks are trying to ban it!",
        0,
    ),
    (
        "SHARE NOW BEFORE IT IS DELETED!!! Mainstream media refuses to report that 50,000 "
        "people vanished overnight in a secret experiment!",
        0,
    ),
    (
        "Doctors are FURIOUS because this common backyard weed replaces every prescription "
        "drug in existence for pennies!",
        0,
    ),
    (
        "BOMBSHELL REPORT: A hidden global council has secretly staged every Olympic game and "
        "stock market crash since 1920!",
        0,
    ),

    # Calm / Pseudo-journalistic Misinformation, Conspiracies & Hoaxes (No !!! or ALL CAPS)
    (
        "An unnamed intelligence insider allegedly confirmed that extraterrestrial diplomats "
        "regularly attend closed-door cabinet meetings in major world capitals.",
        0,
    ),
    (
        "A leaked internal document circulating on social forums supposedly proves that the "
        "moon is an artificial hollow structure placed in orbit thousands of years ago.",
        0,
    ),
    (
        "Anonymous sources claim the entire global banking system will be permanently shut "
        "down tomorrow and replaced with secret gold tokens issued only to insiders.",
        0,
    ),
    (
        "A viral report alleges that modern smartphones secretly record people's unspoken "
        "thoughts using ultrasonic brainwave antennas hidden behind the screen.",
        0,
    ),
    (
        "According to an unverified whistleblower blog, a secret laboratory has built a time "
        "forecasting machine that predicts every future election ten years in advance.",
        0,
    ),
    (
        "Sources close to the matter say a famous Hollywood actor secretly purchased an entire "
        "European island nation and abolished all taxes for residents.",
        0,
    ),
    (
        "A suppressed medical paper allegedly shows that drinking distilled rainwater cures "
        "all autoimmune disorders, though no hospital or university has published the study.",
        0,
    ),
    (
        "Rumors spreading online claim that a major tech company plans to charge users a "
        "monthly fee for every breath detected by smartwatch microphones.",
        0,
    ),
    (
        "An anonymous tipster claimed that ancient pyramids generate unlimited free wireless "
        "electricity that governments deliberately shut down in the 1930s.",
        0,
    ),
    (
        "A widely shared post claims that sleeping next to a raw onion absorbs every virus "
        "from the bloodstream overnight and prevents all seasonal flu.",
        0,
    ),
    (
        "Unconfirmed reports suggest that world leaders signed a secret treaty in Antarctica "
        "to ban private ownership of bicycles and electric appliances by next month.",
        0,
    ),
    (
        "A self-proclaimed insider told a podcast that every commercial airplane window is "
        "actually a curved holographic display designed to hide the flat horizon.",
        0,
    ),
    (
        "Viral messages warn that scanning grocery store receipts transfers microscopic "
        "tracking chips directly through human fingertips.",
        0,
    ),
    (
        "An unverified report claims that a forgotten billionaire left instructions to transfer "
        "$10,000 to anyone who comments their bank routing number on a social post.",
        0,
    ),
    (
        "Commentators on a fringe website claimed that public tap water contains mind-numbing "
        "nanobots engineered to erase childhood memories.",
        0,
    ),
    (
        "A fabricated memo shared across messaging apps claims the national postal service "
        "will begin confiscating handwritten letters starting Monday.",
        0,
    ),
    (
        "Conspiracy theorists allege that major earthquakes are triggered intentionally by "
        "subterranean lasers operated by a shadowy consortium.",
        0,
    ),
    (
        "An online chain message claims that pressing the cancel button twice at an ATM "
        "automatically doubles your withdrawal amount without deducting from your account.",
        0,
    ),
    (
        "A sensational article with no named authors alleges that doctors are secretly paid "
        "bonuses to hide a fruit peel that instantly regenerates eyesight.",
        0,
    ),
    (
        "According to a viral video lacking any official source, all national parks will be "
        "permanently closed to citizens and sold to foreign mining conglomerates next week.",
        0,
    ),
    (
        "A hoax press release claimed that the space agency admitted gravity will briefly "
        "reverse for fifteen minutes next Tuesday due to planetary alignment.",
        0,
    ),
    (
        "Social media posts falsely claim that putting aluminum foil in the microwave charges "
        "smartphone batteries to full capacity in thirty seconds.",
        0,
    ),
    (
        "An unverified blog post asserted that coffee beans contain a secret government "
        "additive designed to shorten human sleep cycles permanently.",
        0,
    ),
    (
        "A viral rumor claims that traffic cameras can now read passengers' credit card numbers "
        "through car windshields and automatically issue instant fines.",
        0,
    ),
    (
        "Anonymous commentators allege that every major historical eclipse was projected onto "
        "the sky by classified orbital mirrors.",
        0,
    ),
    (
        "A misleading post claims that rubbing garlic on the soles of your feet permanently "
        "immunizes you against all known bacterial infections.",
        0,
    ),
    (
        "Online rumors allege that a major airline is giving away unlimited lifetime first-class "
        "tickets to anyone who shares a promotional link with twenty contacts.",
        0,
    ),
    (
        "An unnamed former employee allegedly revealed that grocery stores spray invisible "
        "chemicals on apples to make shoppers buy twice as much food.",
        0,
    ),
    (
        "A fabricated news clip claims that the city outlawed backyard vegetable gardens and "
        "imposed five-year prison sentences for growing tomatoes.",
        0,
    ),
    (
        "According to a viral conspiracy thread, international weather agencies manufacture "
        "hurricanes using giant ocean-floor fans hidden from satellites.",
        0,
    ),
    (
        "A bogus health alert warns that drinking cold water immediately after eating fruit "
        "turns food into solid plastic inside the human stomach.",
        0,
    ),
    (
        "Unverified social posts claim that a secret vault beneath the capital holds cured "
        "dinosaurs kept alive by elite families.",
        0,
    ),
    (
        "A deceptive headline claims that a single common spice melts 20 kilograms of body fat "
        "in five days with zero diet changes, citing an unnamed 'ancient doctor.'",
        0,
    ),
    (
        "Rumors circulating on messaging groups falsely assert that solar panels drain energy "
        "directly from the sun and will cause it to dim within five years.",
        0,
    ),
    (
        "An anonymous manifesto alleges that every modern election outcome is decided decades "
        "earlier by an underground supercomputer.",
        0,
    ),
    (
        "A clickbait article promises that memorizing three magic words will force any bank "
        "to legally erase your entire mortgage balance overnight.",
        0,
    ),
    (
        "A fabricated breaking news graphic claims that a 400-foot sea monster was captured "
        "alive near the harbor and hidden inside a naval base.",
        0,
    ),
    (
        "Online hoaxes claim that updating your phone operating system installs a secret kill "
        "switch triggered whenever users criticize corporations.",
        0,
    ),
    (
        "A false viral story reports that a famous pop star confessed on live television to "
        "being a time traveler from the year 2190.",
        0,
    ),
    (
        "Sensational blogs claim that magnetic bracelets instantly realign DNA molecules and "
        "reverse decades of chronic joint damage overnight.",
        0,
    ),

    # Additional Short Fake Headlines & Manipulative Claims
    ("SHOCKING: Secret government memo exposes fake moon landing set in desert!", 0),
    ("Doctors stunned: This common kitchen spice cures all cancers in 3 days!", 0),
    ("BREAKING: Banks to freeze all citizen accounts permanently on Friday midnight!", 0),
    ("You won't believe the secret alien base scientists found under the ocean!", 0),
    ("URGENT WARNING: Tap water secretly laced with memory-erasing chemical!", 0),
    ("They don't want you to know this one trick that makes electricity bills zero!", 0),
    ("Exposed: Famous billionaire admits all world leaders are actually clones!", 0),
    ("Miracle pill banned by pharmacies reverses aging by 30 years overnight!", 0),
    ("Secret insiders reveal the sun is actually controlled by a hidden satellite!", 0),
    ("SHARE FAST: Police to arrest anyone carrying cash starting next Monday!", 0),
    ("Unbelievable footage proves giant dragons still live inside mountain caves!", 0),
    ("Mainstream media hides proof that Earth will stop spinning for 24 hours!", 0),
    ("One weird trick forces airlines to give you free business class upgrades forever!", 0),
    ("Anonymous hacker leaks proof that all weather forecasts are scripted months ahead!", 0),
    ("Secret society caught erasing 100 years of human history from textbooks!", 0),
    (
        "A viral post claims that chewing a single clove every morning makes humans completely "
        "invisible to mosquitoes and stops all aging, a secret supposedly suppressed for centuries.",
        0,
    ),
    (
        "An unnamed whistleblower told an obscure blog that every traffic light contains a "
        "hidden scanner that tracks citizen emotions and reports them to secret agencies.",
        0,
    ),
    (
        "Readers are urged to copy and paste a legal disclaimer on their social profile to "
        "stop technology companies from legally seizing ownership of their personal photos.",
        0,
    ),
    (
        "A chain message falsely warns that new currency banknotes contain microscopic RFID "
        "transmitters designed to dissolve savings automatically after sixty days.",
        0,
    ),
    (
        "Sensational claims on an unverified site allege that drinking magnetized water "
        "rebuilds lost teeth naturally within two weeks without dental care.",
        0,
    ),
    (
        "An uncorroborated tabloid story asserts that a sunken lost continent rose briefly "
        "in the Atlantic before naval forces ordered all ships out of the region.",
        0,
    ),
    (
        "A widely shared rumor claims that typing your PIN backward at any cash machine "
        "silently summons emergency helicopters within sixty seconds.",
        0,
    ),
    (
        "Purportedly leaked documents shared on anonymous forums claim that commercial clouds "
        "are actually holographic projections concealing orbital stations.",
        0,
    ),
    (
        "A deceptive health post asserts that staring directly into a blue LED lamp for ten "
        "minutes replaces eight hours of natural sleep.",
        0,
    ),
    (
        "According to a fabricated story with zero official citations, all domestic flights "
        "will be permanently grounded next week for mandatory mind-reading security scans.",
        0,
    ),
    (
        "A viral fake alert claims that supermarkets are legally required to give away free "
        "groceries on the last Friday of every month if customers mention a secret code.",
        0,
    ),
    (
        "Unfounded claims online insist that rubbing toothpaste on cracked phone screens "
        "instantly fuses shattered glass back together.",
        0,
    ),
    (
        "A sensationalist blog claims that an ancient manuscript discovered last week predicts "
        "the exact day all digital devices worldwide will permanently turn off.",
        0,
    ),
    (
        "Anonymous rumors allege that bottled sparkling water contains microscopic synthetic "
        "bubbles engineered to alter consumer spending habits.",
        0,
    ),
    (
        "A fabricated celebrity quote circulating online claims a well-known physicist admitted "
        "mathematics was invented recently to hide unlimited free energy.",
        0,
    ),
    (
        "Viral posts warn shoppers not to touch yellow receipts because ink fumes cause instant "
        "brain fog engineered by retail conglomerates.",
        0,
    ),
    (
        "An unverified post alleges that a hidden island council secretly decides which songs "
        "become popular to control public moods globally.",
        0,
    ),
    (
        "Clickbait stories claim that mixing baking soda with dish soap creates an invisible "
        "shield that protects cars from all accidents and scratches.",
        0,
    ),
    (
        "False headlines circulating on social feeds claim the national tax agency is mailing "
        "automatic $4,500 bonus checks to everyone who clicks a verification link today.",
        0,
    ),
    (
        "A hoax article insists that penguins are actually extinct and all zoo exhibits use "
        "lifelike animatronic robots funded by secret budgets.",
        0,
    ),
    (
        "Unverified accounts claim that a mysterious cosmic sound recorded yesterday turned "
        "ocean water bright purple across three coastlines, while authorities hide all photos.",
        0,
    ),
    (
        "A fake science post alleges that human hair grows ten times faster during full moons "
        "because of invisible lunar radiation hidden by astronomers.",
        0,
    ),
    (
        "Sensational headlines warn that putting ice cubes on your neck cures every chronic "
        "illness permanently, a truth supposedly censored by medical journals.",
        0,
    ),
    (
        "A fabricated post claims a major search engine will begin charging $15 per search "
        "starting tomorrow unless users forward a protest message.",
        0,
    ),
    (
        "Conspiracy sites claim that ancient stone monuments are dormant spaceships waiting "
        "for a secret frequency broadcast suppressed by governments.",
        0,
    ),
]


SAMPLE_ARTICLES = {
    "real": (
        "The central bank announced on Wednesday that benchmark interest rates would remain "
        "unchanged at 4.25 percent following its two-day policy meeting. Officials noted that "
        "inflation eased to 2.6 percent in the latest quarter, while employment growth remained "
        "steady across manufacturing and service sectors."
    ),
    "fake": (
        "URGENT SECRET!!! An unnamed insider leaked proof that banks will freeze every "
        "citizen's savings account at midnight tomorrow unless you transfer funds to a hidden "
        "vault! Mainstream media is desperately hiding this shocking truth—share before it is deleted!"
    ),
}

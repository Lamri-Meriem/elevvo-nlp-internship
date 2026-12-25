# Are these labels right? A sample to judge

**Status: these 30 cases have not been fully reviewed by hand.** Two have a first verdict and 28
have none. This is too little to say anything about how many labels are wrong.

224 of the 1,999 hallucinated validation answers are rated as supported by NLI, with a probability of at least 0.9. These are 30 of them, picked at random (seed 42).

They were picked because NLI and the label disagree. So this sample cannot tell
how many labels are wrong in the whole dataset.

For each one, write a verdict: **model wrong** (the answer really conflicts with
or goes beyond the evidence), **label debatable** (the evidence supports the
answer), or **unclear**.

## 1. Record 428
- **Evidence:** Pretty Please is the first album released by Hector on Stilts in 2000.Hector on Stilts (HOS) is an American Indie pop/rock band. The band was originally formed in Tucson, Arizona, in 1998, and currently resides in Albany, New York.
- **Question:** What band originally from Tucson, Arizona and currently from Albany, New York released their first album in 2000?
- **Right answer:** Hector on Stilts
- **Answer labelled hallucinated:** Hector on Stilts is a band that started in Arizona and moved to New York before releasing their first album.
- **First verdict, not fully reviewed by hand:** model wrong
- **Reason:** the evidence never says when the band moved, so "before releasing their
  first album" is added information.

## 2. Record 3842
- **Evidence:** He is currently serving a life sentence at the Federal Correctional Institution, Cumberland, in Maryland, on murder and racketeering charges.The Federal Correctional Institution, Cumberland (FCI Cumberland) is a medium-security United States federal prison for male inmates in Maryland.
- **Question:** Vittorio "Little Vic" Amuso, is a New York mobster and boss of the Lucchese crime family, he is currently serving a life sentence at which medium-security United States federal prison for male inmates in Maryland?
- **Right answer:** Federal Correctional Institution, Cumberland
- **Answer labelled hallucinated:** Vittorio "Little Vic" Amuso is currently incarcerated at the Federal Penitentiary in Cumberland.
- **First verdict, not fully reviewed by hand:** label debatable
- **Reason:** "penitentiary" is another word for prison, and the evidence says he is in
  a federal prison in Cumberland, so it points to the same place.

## 3. Record 5126
- **Evidence:** Kyle Leon Wootton (born 11 October 1996) is an English footballer who plays as a forward for Stevenage, on loan from Scunthorpe United. They play their home games at Broadhall Way in Stevenage.
- **Question:** Where do the team for which Kyle Wootton is currently playing, play their home games ?
- **Right answer:** Broadhall Way
- **Answer labelled hallucinated:** The team for which Kyle Wootton is currently playing their home games at Stevenage.
- **Verdict:** none yet, not reviewed by hand

## 4. Record 6517
- **Evidence:** When the Levees Broke: A Requiem in Four Acts is a 2006 documentary film directed by Spike Lee about the devastation of New Orleans, Louisiana following the failure of the levees during Hurricane Katrina.When Brummies Met Sindhis is a documentary film made by Pakistani documentary filmmaker, Azfar Rizvi.
- **Question:** Which movie was directed by Spike Lee, When the Levees Broke or When Brummies Met Sindhis?
- **Right answer:** When the Levees Broke
- **Answer labelled hallucinated:** Spike Lee directed When Brummies Met Sindhis.
- **Verdict:** none yet, not reviewed by hand

## 5. Record 9863
- **Evidence:** Phillip John Mogg (born 15 April 1948, Wood Green, North London) is the lead singer for the English rock band UFO, which he formed with longtime friends Pete Way and Andy Parker.Dave Peters is an American musician. He was the original guitarist for the band Eighteen Visions, guitarist for the band Throwdown, and, as of 2002, the vocalist for Throwdown.
- **Question:** Are Phil Mogg and Dave Peters musicians?
- **Right answer:** yes
- **Answer labelled hallucinated:** Phil Mogg and Dave Peters are both musical artists.
- **Verdict:** none yet, not reviewed by hand

## 6. Record 4936
- **Evidence:** Despite Fernando Torres continuing to score more than a dozen goals per season, consolidating his status as Spain's top young striker, Atlético were only able to score 40 league goals.Fernando José Torres Sanz (] ; born 20 March 1984) is a Spanish professional footballer who plays as a striker for La Liga club Atlético Madrid and the Spain national team.
- **Question:** Which country did the footballer, who played striker for the Atlético Madrid, play for the national team?
- **Right answer:** Spain
- **Answer labelled hallucinated:** The footballer played for Spain.
- **Verdict:** none yet, not reviewed by hand

## 7. Record 3059
- **Evidence:** Nina Davuluri (born April 20, 1989) is an American public speaker and advocate, who is currently the host of the reality show, “Made In America,” on Zee TV America. As Miss America 2014, she was also the "first contestant of Indian descent to win the Miss America Competition" (as well as the second Asian American).Indian Americans or Indo-Americans are Americans whose ancestry belongs to any of the many ethnic groups of the Republic of India.
- **Question:** What Indo-American public speaker and advocate was Miss America in 2014?
- **Right answer:** Nina Davuluri
- **Answer labelled hallucinated:** Nina Davuluri was the first Indian-American to win the Miss America Competition.
- **Verdict:** none yet, not reviewed by hand

## 8. Record 4689
- **Evidence:** Born in Ann Arbor, Michigan, he graduated from East Lansing High School and Central Michigan University.Central Michigan University (CMU) is a public research university located in Mount Pleasant in the U.S. state of Michigan. Established in 1892, Central Michigan University is one of the largest universities in the state of Michigan and one of the nation's 100 largest public universities.
- **Question:** Ben Poquette graduated from which university established in 1892?
- **Right answer:** Central Michigan University
- **Answer labelled hallucinated:** Ben Poquette attended a Michigan university.
- **Verdict:** none yet, not reviewed by hand

## 9. Record 7905
- **Evidence:** She is best known for being a member of the Fugees and for her critically acclaimed solo album "The Miseducation of Lauryn Hill", which won numerous awards and broke several sales records.Fugees (sometimes The Fugees; formerly Tranzlator Crew) were an American hip hop group who rose to fame in the early-1990s.
- **Question:** Lauryn Hill was a member of which hip hop group?
- **Right answer:** Fugees
- **Answer labelled hallucinated:** Lauryn Hill was once part of a popular music group called Fugees.
- **Verdict:** none yet, not reviewed by hand

## 10. Record 8230
- **Evidence:** Ashley Force Hood (born November 29, 1982) is a former Top Fuel Funny Car (TF/FC) drag racer for John Force Racing. Funny cars are characterized by having tilt-up fiberglass or carbon fiber automotive bodies over a custom fabricated chassis, giving them an appearance vaguely approximating manufacturers' showroom models.
- **Question:** Ashley Force Hood, a former Top Fuel drag racer, drives what type of drag car that is known for its tilt-up bodies?
- **Right answer:** Funny Car
- **Answer labelled hallucinated:** Ashley Force Hood drives a unique type of drag car called the Fiberglass Car which has a tilt-up body.
- **Verdict:** none yet, not reviewed by hand

## 11. Record 2632
- **Evidence:** Ren and Stimpy, created by John Kricfalusi, are the title characters in the American-Canadian animated television series "The Ren & Stimpy Show".The Ren & Stimpy Show is an American animated series created by John Kricfalusi for Nickelodeon.
- **Question:** Ren and Stimpy, created by John Kricfalusi, are the title characters in which American-Canadian animated television series, for Nickelodeon?
- **Right answer:** The Ren & Stimpy Show
- **Answer labelled hallucinated:** Ren and Stimpy created a show for Nickelodeon.
- **Verdict:** none yet, not reviewed by hand

## 12. Record 730
- **Evidence:** Kota Shivaram Karanth (10 October 1902 – 9 December 1997) was a Kannada writer, social activist, environmentalist, Yakshagana artist, film maker and thinker.Yakshagana ( Kannada : "ಯಕ್ಷಗಾನ", Tulu : "ಆಟ") is a traditional theatre form that combines dance, music, dialogue, costume, make-up, and stage techniques with a unique style and form.
- **Question:** K. Shivaram Karanth is what type of artist, which combines dance, costum, makeup, and dialogue?
- **Right answer:** Yakshagana
- **Answer labelled hallucinated:** K. Shivaram Karanth is an artist in dance and theatre.
- **Verdict:** none yet, not reviewed by hand

## 13. Record 8968
- **Evidence:** Cabañeros National Park (in Spanish: "Parque Nacional de Cabañeros") is a national park in the Montes de Toledo, Spain.Teide National Park (Spanish: "Parque nacional del Teide" , ] ) is a national park located in Tenerife (Canary Islands, Spain).
- **Question:** Which is located in Tenerife (Canary Islands, Spain) Teide National Park or Cabañeros National Park?
- **Right answer:** Teide National Park
- **Answer labelled hallucinated:** Cabañeros National Park is located in Tenerife.
- **Verdict:** none yet, not reviewed by hand

## 14. Record 1245
- **Evidence:** Gareth Lewis (born 25 January 1973 in London) is an English film director. Lewis' first film was a 2001 short, "Tears of a Clown", which he followed in 2006 with a second short "Normal for Norfolk" which starred Stephen Campbell Moore and Tim Pigott-Smith.Stephen Campbell Moore (born Stephen Moore Thorpe; 30 November 1977) is an English actor, best known for his roles in the Alan Bennett play "The History Boys" and its subsequent film.
- **Question:** Gareth Lewis's second short starred an actor best known for his roles in what Alan Bennett play?
- **Right answer:** The History Boys
- **Answer labelled hallucinated:** "Normal for Norfolk" starred the actor in "The History Boys".
- **Verdict:** none yet, not reviewed by hand

## 15. Record 1581
- **Evidence:** It was written by William H. Macy, who also has a small role in the film, and premiered on HBO on May 21, 1995. Macy has described himself as "sort of a Middle American, WASPy, Lutheran kind of guy... Everyman".
- **Question:** Which actor, who describes himself as an ..."Everyman," wrote the film Above Suspicion?
- **Right answer:** was written by William H. Macy
- **Answer labelled hallucinated:** The film Above Suspicion was self-described by William H. Macy, who is an Everyman.
- **Verdict:** none yet, not reviewed by hand

## 16. Record 2022
- **Evidence:** Howard Knob (variant: Howard's Knob) is a mountain in the North Carolina High Country, located in the town of Boone. The mountain has an elevation of 4396 ft above sea level, and rises nearly 1000 ft above the town of Boone and the campus of Appalachian State University.Appalachian State University (also referred to as Appalachian, App State, App, ASU) is a comprehensive (Master's L), public, coeducational university in Boone, North Carolina, United States.
- **Question:** Howard Knob rises nearly 1000 ft above the town of Boone and a campus also referred to as?
- **Right answer:** Appalachian, App State, App, ASU
- **Answer labelled hallucinated:** The mountain rises nearly 1000 ft above the town of Boone and Howard University.
- **Verdict:** none yet, not reviewed by hand

## 17. Record 7706
- **Evidence:** Almond Blossoms is from a group of several paintings made in 1888 and 1890 by Vincent van Gogh in Arles and Saint-Rémy, southern France of blossoming almond trees. The works reflect the influence of Impressionism, Divisionism, and Japanese woodcuts. "Almond Blossom" was made to celebrate the birth of his nephew and namesake, son of his brother Theo and sister-in-law Jo.Johanna Gezina "Jo" van Gogh-Bonger (4 October 1862 – 2 September 1925) was the wife of Theo van Gogh, art dealer, and the sister-in-law of the painter Vincent van Gogh and key player in the growth of Vincent's fame.
- **Question:** During what years were the group of paintings which included "Almond Blossom" painted by Vincent van Gogh and made to celebrate the key player in the growth of his fame?
- **Right answer:** 1888 and 1890
- **Answer labelled hallucinated:** Vincent van Gogh painted "Almond Blossoms" between 1888 and 1890, and to celebrate the birth of his nephew and key player in his fame.
- **Verdict:** none yet, not reviewed by hand

## 18. Record 3791
- **Evidence:** The show premiered June 22, 2017 on ABC with hostess Rita Ora, and "architects" Backstreet Boys' Nick Carter, the Spice Girls' Emma Bunton and Timbaland. He is also the older brother of singer Aaron Carter and the late Leslie Carter.
- **Question:** What singer is the backstreet boy that worked on the show "boy band" the older brother of?
- **Right answer:** Aaron Carter
- **Answer labelled hallucinated:** The Backstreet Boys' Nick Carter worked on the show "Boy Band" and was the older brother of Aaron Carter.
- **Verdict:** none yet, not reviewed by hand

## 19. Record 9394
- **Evidence:** Puppy is an independent Australian feature film starring Nadia Townsend, Bernard Curry, Sally Bull, and Terence Donovan.Bernard Curry (born 27 March 1974) is a Sydney-based Australian actor, best known for his role in soap operas as Luke Handley in "Neighbours" and Hugo Austin in "Home and Away".
- **Question:** When was the Sydney-based Australian actor born, best known for his role in soap operas and also a star of Puppy?
- **Right answer:** 27 March 1974
- **Answer labelled hallucinated:** Bernard Curry was born in 1974.
- **Verdict:** none yet, not reviewed by hand

## 20. Record 4300
- **Evidence:** She was raised in Colorado, Texas, New York, and New Jersey, and educated at Boston University and the University of Colorado.Boston University (commonly referred to as BU) is a private research university located in Boston, Massachusetts.
- **Question:** Andrea Hollander Budy is an American poet, originally born in Berlin, Germany, educated at Boston University and the University of Colorado, BU is a private research university located in Boston, in which state?
- **Right answer:** Massachusetts
- **Answer labelled hallucinated:** Andrea Hollander Budy is an American poet, originally born in Berlin, Germany, educated at Boston University and the University of Colorado. She was raised in multiple states, including Massachusetts, where BU is located.
- **Verdict:** none yet, not reviewed by hand

## 21. Record 4191
- **Evidence:** One focus of his work has been the research of J. B. S. Haldane.John Burdon Sanderson Haldane ( ; 5 November 1892 – 1 December 1964) was a British-born scientist known for his work in the study of physiology, genetics, evolutionary biology, and in mathematics, where he made innovative contributions to the fields of statistics and biostatistics.
- **Question:** Dronamraju Krishna Rao focused his work on the research of this british-born scientist who passed on 1 december what year?
- **Right answer:** 1964
- **Answer labelled hallucinated:** Dronamraju Krishna Rao focused on the research of J. B. S. Haldane, who passed away in the 1960s.
- **Verdict:** none yet, not reviewed by hand

## 22. Record 924
- **Evidence:** William Gurstelle (born March 29, 1956) is an American nonfiction author, magazine writer, and inventor. He is a feature columnist for "Make" magazine and a columnist and contributing editor at "Popular Science" magazine.Make: (or "MAKE:") is an American bimonthly magazine published by Maker Media which focuses on do it yourself (DIY) and/or DIWO (Do It With Others) projects involving computers, electronics, robotics, metalworking, woodworking and other disciplines.
- **Question:** What do it yourself magazine does William Gurstelle write for?
- **Right answer:** Make
- **Answer labelled hallucinated:** William Gurstelle writes for "Popular Science."
- **Verdict:** none yet, not reviewed by hand

## 23. Record 3518
- **Evidence:** Bazooka Girl (Chinese: 火箭炮姑娘, Pinyin: Huǒjiànpào gūniang) (real name: Cristiana Cucchi, Chinese: 郑玉婷, Pinyin: Zhèngyùtíng) is a eurobeat (originating from Italo disco) vocalist and one of the most well-known names on "HI-NRG Attack", an Italian record label. Her speedy and energetic songs, especially her hit, a Chinese New Year song in English called "Velfarre 2000", have charmed many C-Eurobeat fans.Italo disco (sometimes hyphenated, such as Italo-disco, subjected to varying capitalization, or abbreviated as Italo) is a genre of pop music which originated in Italy and was mainly produced from the late 1970s to the late 1980s.
- **Question:** What genre of music from the late 1970s to late 1980s includes the hit song Velfarre 2000 by the artist Bazooka Girl?
- **Right answer:** Italo disco
- **Answer labelled hallucinated:** The hit song Velfarre 2000 by the artist Bazooka Girl belongs to Eurodance genre.
- **Verdict:** none yet, not reviewed by hand

## 24. Record 6418
- **Evidence:** The show ran for seven long years and starred Shweta Tiwari, Cezzane Khan (who was later replaced by Hiten Tejwani), and Ronit Roy in lead roles; Urvashi Dholakia and Geetanjali Tikekar as the main antagonists.Hiten Tejwani (born 5 March 1974) is an Indian television actor from Mumbai, India known for his portrayal in serials such as "Kyunki Saas Bhi Kabhi Bahu Thi", "Kutumb", and "Pavitra Rishta".
- **Question:** When was the actor born who replaced Cezzane Khan in Kasautii Zindagii Kay?
- **Right answer:** born 5 March 1974
- **Answer labelled hallucinated:** The actor was born in 1974.
- **Verdict:** none yet, not reviewed by hand

## 25. Record 6636
- **Evidence:** Jaques-Dalcroze, trained under Rudolf von Laban in Hamburg, Germany, and in 1924 established her own dance studio at Tallinn, Estonia, and promoted modern dance and mime based on classical ballet. His work laid the foundations for Laban Movement Analysis, Labanotation (Kinetography Laban), other more specific developments in dance notation and the evolution of many varieties of Laban Movement Study.
- **Question:** Who can Gerd Neggo's influences and training in Laban Movement study be traced back to?
- **Right answer:** Rudolf von Laban
- **Answer labelled hallucinated:** Gerd Neggo's influences and training in Laban Movement study can be traced back to Jacques-Dalcroze, who established her own dance studio at Tallinn, Estonia.
- **Verdict:** none yet, not reviewed by hand

## 26. Record 6511
- **Evidence:** Fall Martin ("Case Martin") was a plan created by Field Marshal Gerd von Rundstedt in late 1944 during World War II.Karl Rudolf Gerd von Rundstedt (12 December 1875 – 24 February 1953) was a Field Marshal in the Wehrmacht of Nazi Germany during World War II.
- **Question:** What is the birth date of this Field Marshal during WWII, who created the Fall Martin plan?
- **Right answer:** 12 December 1875
- **Answer labelled hallucinated:** The Field Marshal's birth date is uncertain.
- **Verdict:** none yet, not reviewed by hand

## 27. Record 8558
- **Evidence:** Vadez worked as lead visual supervisor in acclaimed films such as "10,000 BC" (2008), "" (2008), "John Carter" (2012), "World War Z" (2013), "Maleficent" (2014), "The Jungle Book" (2016) for which he won the Academy Award for Best Visual Effects at 89th Academy Awards.John Carter is a 2012 American science fiction action film directed by Andrew Stanton from a screenplay written by Stanton, Mark Andrews, and Michael Chabon.
- **Question:** Adam Valdez worked on the 2012 sci-fi film directed by whom?
- **Right answer:** Andrew Stanton
- **Answer labelled hallucinated:** Adam Valdez worked on the science fiction film "John Carter" (2012), directed by Mark Andrews.
- **Verdict:** none yet, not reviewed by hand

## 28. Record 3011
- **Evidence:** It is Psy's debut album for YG Entertainment.YG Entertainment Inc. (Korean: YG 엔터테인먼트) is a South Korean entertainment company established in 1996 by Yang Hyun-suk.
- **Question:** PsyFive is the debut album from Psy for the entertainment company established by whom?
- **Right answer:** Yang Hyun-suk
- **Answer labelled hallucinated:** PsyFive is the debut album from Psy for a Korean entertainment company.
- **Verdict:** none yet, not reviewed by hand

## 29. Record 2807
- **Evidence:** Magnus Christensen (born 20 August 1997 in Frederikshavn, Denmark) is a Danish footballer, who plays as a midfielder for Danish Superliga side AaB.AaB Fodbold, also referred to as Aalborg BK or AaB, is a professional football team of Danish sports conglomerate Aalborg Boldspilklub, located in Aalborg.
- **Question:** What team does Magnus Christensen play for that is located in Aalborg?
- **Right answer:** AaB Fodbold
- **Answer labelled hallucinated:** Magnus Christensen plays for AaB.
- **Verdict:** none yet, not reviewed by hand

## 30. Record 4487
- **Evidence:** The Black Mafia, also known as the Muslim Mafia, Muslim Mob, Philadelphia Black Mafia, or PBM is a Philadelphia-based African-American organized crime syndicate.The numbers game, also known as the numbers racket, the policy racket, the Italian lottery, the policy game, or the daily number is a form of illegal gambling or illegal lottery played mostly in poor and working class neighborhoods in the United States, wherein a bettor attempts to pick three digits to match those that will be randomly drawn the following day.
- **Question:** The Black Mafia, also known as the Muslim Mafia, Muslim Mob, Philadelphia Black Mafia, or which acronym, is a Philadelphia-based African-American organized crime syndicate, Black Mafia was also engaged in traditional organized crime activities such as number running, The numbers game, also known as the numbers racket, the policy racket, the Italian lottery, the policy game, or the daily number is a form of illegal gambling or illegal lottery played mostly in poor and working class neighborhoods in the United States, wherein a bettor attempts to pick three digits to match those that will be randomly drawn the following day?
- **Right answer:** PBM
- **Answer labelled hallucinated:** The Black Mafia, also known as the Muslim Mafia, Muslim Mob, Philadelphia Black Mafia, or PBM is a Philadelphia-based African-American organized crime syndicate, and was also engaged in traditional organized crime activities such as the illegal numbers game.
- **Verdict:** none yet, not reviewed by hand

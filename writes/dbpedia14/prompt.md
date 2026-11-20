You are writing the initial weights of a small neural-network text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

English encyclopedia titles and short descriptions. Classify the entity described: 'company' (business organisation), 'educational_institution' (school or university), 'artist' (creator or performer), 'athlete' (sportsperson), 'office_holder' (person holding public office), 'mean_of_transportation' (vehicle or transport type), 'building' (constructed structure), 'natural_place' (geographical feature), 'village' (settlement), 'animal' (animal species or taxon), 'plant' (plant species or taxon), 'album' (recorded music release), 'film' (motion picture), 'written_work' (book, publication or other literary work).

Classes, in output order: `company`, `educational_institution`, `artist`, `athlete`, `office_holder`, `mean_of_transportation`, `building`, `natural_place`, `village`, `animal`, `plant`, `album`, `film`, `written_work`

## The network

- Input: a binary bag-of-words vector over the 2000 vocabulary terms listed below. A term is 1 if it occurs in the text, else 0. Terms are lowercased unigrams and bigrams (two tokens joined by one space). Placeholders: `<url>` any link, `<phone>` a phone number, `<email>` an email address, `<num>` any number, and masked fields such as `<money>`, `<name>`, `<date>`, `<time>`.
- Hidden layer: exactly 16 units, `h_j = ReLU(bias_j + sum over terms of weight_j[term] * x[term])`.
- Output layer: one logit per class, `logit_c = bias_c + sum_j weight_c[j] * h_j`, followed by softmax.

Every weight you do not write starts near zero, and the network will afterwards be trained on labelled examples starting from your weights. Make each hidden unit a detector for one recognisable cue, give it a short descriptive name, and connect it to the classes it is evidence for.

## Rules

- Exactly 16 hidden units. Each has a `name`, a `bias` in [-1, 1], and `weights`: at most 60 vocabulary terms, each with a weight in [-3, 3]. Use only terms copied exactly from the vocabulary; terms not in it are discarded.
- Output: `bias` with one number per class and `weights` with, per class, a list of 16 numbers (one per hidden unit, in order), all in [-3, 3].
- Reply with one JSON object and nothing else, in this shape:

```json
{
  "hidden_units": [
    {"name": "...", "bias": 0.0, "weights": {"term": 1.5, "other term": -0.5}}
  ],
  "output": {
    "bias": {"company": 0.0, "educational_institution": 0.0, "artist": 0.0, "athlete": 0.0, "office_holder": 0.0, "mean_of_transportation": 0.0, "building": 0.0, "natural_place": 0.0, "village": 0.0, "animal": 0.0, "plant": 0.0, "album": 0.0, "film": 0.0, "written_work": 0.0},
    "weights": {"company": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "educational_institution": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "artist": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "athlete": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "office_holder": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "mean_of_transportation": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "building": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "natural_place": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "village": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "animal": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "plant": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "album": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "film": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "written_work": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
  }
}
```

## Vocabulary (2000 terms, most frequent first)

the
a
is
in
<num>
of
and
is a
was
in the
by
it
of the
to
in <num>
as
on
for
an
s
<num> <num>
from
at
with
it is
born
the <num>
he
it was
also
is the
its
is an
known
was a
family
<num> and
has
a <num>
district
county
<num> in
american
<num> is
first
located
on the
to the
by the
that
who
species
at the
his
which
village
<num> the
released
<num> was
film
new
and the
for the
one
united
as a
or
are
album
a village
species of
south
known as
school
village in
states
united states
a species
of <num>
built
north
national
and <num>
located in
born <num>
directed
based
this
two
as the
company
directed by
the first
to <num>
genus
from the
<num> it
central
she
name
river
world
<num> to
one of
after
high
from <num>
part
west
an american
district of
member
population
he was
state
university
published
city
was the
the united
found
east
province
album by
<num> by
member of
with the
part of
during
been
was an
founded
and is
th
<num> th
but
about
former
may
be
house
also known
politician
were
family it
only
second
m
british
between
km
<num> km
written
plant
band
and was
<num> s
within
january
on <num>
historic
march
is located
january <num>
september
english
her
census
film directed
october
released in
class
was released
three
march <num>
june
under
war
served
their
played
september <num>
music
novel
november
april
october <num>
may <num>
into
the national
the family
college
august
most
and a
<num> census
all
november <num>
found in
rural
produced
july
june <num>
april <num>
named
since
u
the film
december
public
had
<num> he
navy
series
other
book
december <num>
best
high school
currently
august <num>
through
iran
july <num>
year
february
persian
population was
was built
february <num>
group
york
is found
built in
genus of
was <num>
western
with a
founded in
school is
john
area
its population
approximately
rural district
census its
province iran
records
iran at
released on
story
of a
new york
st
native
the album
approximately <num>
up
years
singer
where
not
the second
building
she was
de
e
small
studio
he is
poland
families
u s
endemic
well
romanized
california
romanized as
mi
also romanized
including
four
a genus
endemic to
a member
lies
time
long
in a
over
district in
they
german
<num> families
international
<num> mi
professional
established
administrative
<num> m
has been
french
the school
later
to be
born in
has a
during the
northern
rock
have
i
league
when
voivodeship
before
made
kilometres
originally
player
gmina
school in
voivodeship in
southern
until
administrative district
starring
at <num>
mountain
football
england
km <num>
the administrative
australia
near
based in
more
<num> kilometres
c
of gmina
plant in
river is
is one
published in
india
it has
native to
world war
eastern
written by
about <num>
the genus
a former
students
early
register
kilometres <num>
footballer
it lies
lake
river in
university of
places
germany
<num> as
won
based on
studio album
was founded
third
the company
national register
designed
service
canada
is endemic
america
debut
both
produced by
the central
canadian
d
plays
listed
ship
regional
many
ii
being
now
of historic
co
register of
capital
east of
historic places
moth
sea
served as
several
japanese
tributary
a historic
single
author
the village
as well
church
located at
b
called
used
largest
recorded
the university
tributary of
party
main
known for
west of
<num> on
under the
label
river the
lies approximately
than
short
established in
since <num>
education
career
town
private
<num> film
flowering
region
writer
white
the u
common
was born
independent
well as
major
owned
same
home
australian
team
became
there
royal
launched
range
no
poland it
indian
drama
work
house of
<num> march
street
the same
title
some
island
the city
record
features
original
artist
people
novel by
along
<num> may
such
schools
five
number
between <num>
then
style
william
science
general
state of
century
around
<num> january
large
population of
comedy
is also
<num> october
london
<num> june
a tributary
<num> december
<num> april
a river
<num> september
formerly
park
<num> february
habitat
central district
james
italian
japan
j
the world
a small
described
of flowering
<num> july
<num> november
<num> august
a public
is <num>
late
r
includes
stars
published by
life
the regional
san
the new
out
government
t
uss
school located
black
the only
footballer who
a moth
country
best known
regional capital
after the
on a
president
romania
as an
songs
aircraft
commonly
the third
business
award
<num> she
a population
last
places in
while
democratic
city of
moth of
live
the name
release
was established
history
can
set
fiction
length
which is
george
secondary
production
for his
ft
previously
songwriter
operated
l
and has
services
a british
into the
representatives
road
listed on
<num> a
following
community
minister
such as
which was
china
natural
<num> at
side
war ii
see
development
robert
the american
of representatives
magazine
the royal
top
day
album was
north of
old
pennsylvania
mi north
mi south
<num> ft
include
like
academy
down
david
center
club
in romania
of plant
russian
washington
<num> with
drama film
chinese
the south
full
the largest
in new
musician
union
south of
built by
brazil
over <num>
the north
municipality
playing
by a
current
in north
to a
was first
who played
he played
a mountain
young
is known
end
lead
africa
<num> american
texas
began
th century
the band
summer
added
television
marine
tropical
released by
sold
and in
located on
he has
massachusetts
elected
the state
producer
art
europe
for a
known by
rock band
<num> uss
until <num>
by american
is part
the book
central poland
republic
la
six
children
k
serving
france
mountains
an english
commissioned
of his
opened
states navy
design
that was
air
office
leaves
school district
serves
fourth
plants
won the
red
bay
corporation
director
film was
contains
uk
coast
line
works
books
started
plays for
research
usa
forests
system
and starring
michael
albums
named after
politician and
up to
us
local
and directed
just
in south
s <num>
h
metres
w
inc
the most
valley
where it
grows
designed by
p
paul
flowering plant
language
arts
played for
popular
mexico
son
o
place
river of
great
often
form
technology
situated
play
a private
village has
type
miles
is native
<num> metres
spanish
man
zealand
charles
new zealand
is currently
ohio
song
a canadian
non
limited
that is
f
seat
movie
the story
gastropod
newspaper
level
thomas
secondary school
site
was listed
received
created
of its
<num> students
g
times
virginia
collection
more than
kingdom
as of
considered
division
journal
catholic
during world
north america
<num> for
comedy film
was named
m <num>
columbia
death
first published
florida
association
love
green
early <num>
political
back
assembly
tall
added to
representing
middle
owned by
construction
institute
tree
loss
was also
although
centre
campus
a japanese
off
republican
wales
included
the common
left
mm
retired
very
<num> mm
s first
video
areas
she is
who plays
singer songwriter
tracks
these
represented
members
the west
the early
the town
media
oldest
its natural
hms
flows
who was
age
house is
written and
of new
had a
chief
re
water
was originally
wing
<num> years
royal navy
feature
games
pop
various
parish
the title
feet
and his
is based
wide
<num> when
law
flowers
described by
brown
late <num>
the district
version
an album
educational
sometimes
the main
threatened
use
the original
within the
forest
los
the house
area of
public high
films
the late
citation
laid
ontario
academic
headquartered
stories
town of
s and
hill
school of
department
n
than <num>
united kingdom
museum
pacific
number of
minister of
hall
richard
african
governor
needed
offers
metal
was described
against
blue
from a
european
film is
<num> of
role
car
the british
star
among
the building
composer
<num> through
commonly known
the river
each
own
along with
game
festival
completed
free
subtropical
named for
president of
series of
primarily
across
commercial
consists
football league
threatened by
<num> until
a french
a new
the last
asia
have been
school was
christian
senate
for its
the novel
formed
headquartered in
seven
jazz
olympics
common name
joseph
citation needed
light
the area
york city
habitat loss
marine gastropod
million
a large
fifth
throughout
border
is about
right
compilation
highest
names
king
square
is threatened
noted
singles
founded by
season
served in
developed
peter
politician who
same name
operated by
consists of
through the
mollusk
by habitat
held
run
post
worked
featuring
municipality of
perennial
launched on
science fiction
in his
moved
snail
famous
the fourth
was published
final
in northern
was one
carolina
the municipality
the southern
actor
is in
this species
due
saint
gastropod mollusk
jr
council
senior
south east
irish
was designed
and other
manufacturer
society
most of
near the
little
mount
university in
mid
father
gold
who is
order
products
social
states it
the church
having
the debut
they are
henry
or tropical
subtropical or
open
recording
constructed
an australian
grades
the western
italy
project
v
end of
laid down
guitarist
who served
<num> feet
record label
he served
artists
southeast
according
institution
college is
died
different
mollusk in
stage
according to
competed
is now
referred
region of
street in
film the
greek
sixth
few
the time
engine
roman
the uk
solo
angeles
debut album
growing
leading
operates
<num> miles
islands
los angeles
management
northwest
track
album released
grade
military
provides
cd
appeared
between the
cm
featured
where he
land
primary
historical
lower
comic
the northern
winning
fantasy
north east
period
a marine
mi east
modern
referred to
due to
related
<num> hms
head
snail a
and produced
a single
chicago
he also
illinois
was elected
you
mainly
moist
the oldest
much
species is
ltd
parts
<num> st
edition
board
swedish
a two
active
industry
was not
for <num>
of sea
north west
of two
orchid
<num> people
house the
out of
show
a number
civil
musical
prior
turkey
states the
the lead
opened in
action
and it
point
<num> cm
baseball
acquired
election
leader
official
the current
an independent
church is
covers
company was
son of
the east
was produced
football player
women
republic of
and its
power
it grows
player who
engineering
ireland
school and
a german
half
village of
jersey
sea snail
<num> summer
is named
<num> million
american politician
mary
ocean
south west
above
can be
editor
southwest
in central
ship of
miles <num>
painter
a novel
them
church in
eight
county new
revival
story of
submarine
summer olympics
traditional
creek
hit
was laid
film festival
with <num>
federal
michigan
peak
distributed
the lake
actress
built for
elevation
living
notable
total
bank
dutch
mayor
my
section
flowering plants
was added
ep
will
publishing
there are
was launched
close
a retired
an italian
was part
as part
edward
in east
lake is
would
and one
ecuador
medal
northeast
took
class of
shrub
training
peer
successful
buildings
norway
prior to
ships
documentary
the french
upper
a high
electric
in southern
entertainment
about the
college of
companies
dr
roles
lost
ten
army
brother
lake in
market
of this
big
making
name of
sound
chart
new jersey
reviewed
still
with an
dark
him
press
the best
<num> after
and commissioned
medical
tv
grand
russia
oregon
and released
history of
men
better
film written
his first
low
ice
plants in
subsidiary
this is
church of
south wales
previous
currently plays
degree
born january
cover
special
is best
the top
introduced
louis
species in
become
district <num>
the former
yellow
norwegian
peer reviewed
poet
francisco
however
known from
available
awards
present
along the
field
higher
of which
secretary
similar
whose
college in
greater
lee
vessel
collection of
model
program
mark
tamil
boat
round
around the
philippines
parliament
to as
avenue
firm
headquarters
el
novels
wingspan
and politician
countries
it had
mostly
legislative
variety
copies
group of
height
horror
the college
governor of
lawyer
range of
stone
the eastern
tropical moist
war i
working
founder
habitat is
the two
the year
moths
student
and later
set in
together
children s
command
s state
township
new south
silver
born march
georgia
silent
structure
also a
habitats
do
the fifth
has also
renamed
side of
spain
also the
atlantic
went
prominent
affiliated
roman catholic
in its
in japan
railway
grades <num>
including the
news
because
destroyer
mi west
radio
studies
though
fish
is situated
so
al
and as
sports
tour
c <num>
court
representing the
today
album of
around <num>
became a
metres <num>
what
with his
metal band
moth in
moved to
online
pinyin
wife
as one
station
daily
feet <num>
on october
born may
the following
elected to
far
his career
junior
medium
school for
ye
reported
british columbia
real
software
a lake
by john
health
billboard
complex
placed
signed
born september
joined
a series
has an
version of
born october
mayor of
schools in
self
south africa
body
lives
the us
book by
scottish
situated in
the end
a major
commission
midfielder
was recorded
award for
building was
girls
hospital
tower
victoria
brick
female
born august
in london
operating
wingspan is
wrote
another
played in
annual
born july
film starring
hong
offices
quebec
an indian
paris
transport
came
frank
kong
s the
born april
championship
reached
of her
representative
boys
network
position
term
the wingspan
was directed
born december
cup
no <num>
the german
company is
into a
compilation album
composed
recorded in
usually
downtown
entered
mountain in
events
smith
architect
attended
band s
in an
naval
major league
building in
committee
martin
of orchid
the country
follows
the border
brothers
of their
the highest
a part
lived
success
and also
nine
feed
hong kong
the canadian
born june
brand
chain
maryland
mixed
a republican
ground
he won
woman
in eastern
list
way
boston
san francisco
seventh
southeastern
in west
jack
others
navy during
appointed
base
minnesota
natural habitat
on september
over the
parts of
polish
simply
film stars
principal
the species
sponsored
bird
designated
did
distribution
dvd
hotel
journalist
the great
heavy
soviet
<num> album
colorado
liberal
location
of three
the history
this album
front
by <num>
they were
addition
information
performance
van
american football
seasons
students in
are a
company in
initially
publication
larvae
malaysia
house was
master
on june
the indian
the journal
the son
to its
who currently
foundation
girl
members of
born february
contemporary
mountain of
of an
operations
property
studied
trade
department of
weekly
comics
graduate
national park
wood
worldwide
crime
for best
pictures
county in
generally
on march
on november
variety of
a few
alternative
and an
philadelphia
scotland
<num> novel
important
in india
force
league baseball
performed
and then
subfamily
arabic
born november
in september
programs
senator
sir
<num> from
manga
nominated
of north
and their
common names
forward
on may
upon
band the
battle
institute of
before <num>
jean
province of
states and
systems
toronto
brazilian
dry
herb
hip
indonesia
sponsored by
the other
era
family of
had been
national football
only in
class destroyer
foreign
of moth
on april
launched in
lieutenant
south america
<num> which
existence
financial
good
in western
made his
me
the ship
bill
executive
queen
the group
when he
east central
hits
never
plays as
public school
character
graduated
tom
was written
a united
company based
ran
santa
professor
second album
southwestern
thriller
arizona
frame
length of
organization
grows in
houses
in november
make
night
north carolina
tennessee
and south
counties
full length
better known
latin
prize
sciences
competed in
constituency
elevation of
the series
was in
appeared in
at a
feed on
it contains
meaning
mrs
through <num>
via
<num> british
building is
hockey
in australia
nd
the democratic
earlier
india it
when the
a short
album the
fleet
per
playing for
prime
sister
heart
number <num>
once
who has
district is
eastern poland
global
runs
don
led
of germany
airline
any
<num> but
<num> nd
steam
subsidiary of
album from
is considered
passenger
singer and
a book
almost
publisher
the english
administration
argentina
company that
completed in
korean
mexican
professional footballer
the region
wisconsin
in san
mile
adapted
dedicated
in this
it stars
neighborhood
of south
scientific
the larvae
<num> under
by his
diocese
district the
time of
culture
running
the philippines
arthur
has <num>
ss
th district
<num> story
beetle
is published
it features
joe
rivers
throughout the
writing
chairman
double
illustrated
peru
ray
about a
again
sri
sydney
czech
lowland
pomeranian
the war
basin
coastal
in january
politician he
purchased
snails
well known
<num> square
and built
co educational
pomeranian voivodeship
a national
called the
a professional
area was
draft
gun
issue
masovian
masovian voivodeship
source
county masovian
hop
premier
shaped
using
appearance
for her
in may
in which
studios
teacher
castle
extinct
followed
louisiana
rapper
recordings
rugby
volume
fire
korea
married
montane
the australian
titled
acquired by
arctiidae
diocese of
industrial
pre
summit
to have
a democratic
album is
beginning
an elevation
space
commissioned on
created by
its name
state university
butterfly
captain
cricketer
there is
school the
selected
x
adult
alps

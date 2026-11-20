You are writing the initial weights of a small neural-network text classifier by hand. This prompt is your entire input. Do not use any tools beyond reading this prompt: no web search, no reading other files, no code execution. Answer from your own knowledge only, in a single reply.

## The task

English customer-support messages sent to a digital bank's chat. The class names describe the customer's intent; choose the one that most specifically describes their request or problem.

Classes, in output order (77): `activate_my_card`, `age_limit`, `apple_pay_or_google_pay`, `atm_support`, `automatic_top_up`, `balance_not_updated_after_bank_transfer`, `balance_not_updated_after_cheque_or_cash_deposit`, `beneficiary_not_allowed`, `cancel_transfer`, `card_about_to_expire`, `card_acceptance`, `card_arrival`, `card_delivery_estimate`, `card_linking`, `card_not_working`, `card_payment_fee_charged`, `card_payment_not_recognised`, `card_payment_wrong_exchange_rate`, `card_swallowed`, `cash_withdrawal_charge`, `cash_withdrawal_not_recognised`, `change_pin`, `compromised_card`, `contactless_not_working`, `country_support`, `declined_card_payment`, `declined_cash_withdrawal`, `declined_transfer`, `direct_debit_payment_not_recognised`, `disposable_card_limits`, `edit_personal_details`, `exchange_charge`, `exchange_rate`, `exchange_via_app`, `extra_charge_on_statement`, `failed_transfer`, `fiat_currency_support`, `get_disposable_virtual_card`, `get_physical_card`, `getting_spare_card`, `getting_virtual_card`, `lost_or_stolen_card`, `lost_or_stolen_phone`, `order_physical_card`, `passcode_forgotten`, `pending_card_payment`, `pending_cash_withdrawal`, `pending_top_up`, `pending_transfer`, `pin_blocked`, `receiving_money`, `Refund_not_showing_up`, `request_refund`, `reverted_card_payment?`, `supported_cards_and_currencies`, `terminate_account`, `top_up_by_bank_transfer_charge`, `top_up_by_card_charge`, `top_up_by_cash_or_cheque`, `top_up_failed`, `top_up_limits`, `top_up_reverted`, `topping_up_by_card`, `transaction_charged_twice`, `transfer_fee_charged`, `transfer_into_account`, `transfer_not_received_by_recipient`, `transfer_timing`, `unable_to_verify_identity`, `verify_my_identity`, `verify_source_of_funds`, `verify_top_up`, `virtual_card_not_working`, `visa_or_mastercard`, `why_verify_identity`, `wrong_amount_of_cash_received`, `wrong_exchange_rate_for_cash_withdrawal`

## The network

- Input: a binary bag-of-words vector over the 2000 vocabulary terms listed below. A term is 1 if it occurs in the text, else 0. Terms are lowercased unigrams and bigrams (two tokens joined by one space). Placeholders: `<url>` any link, `<phone>` a phone number, `<email>` an email address, `<num>` any number, and masked fields such as `<money>`, `<name>`, `<date>`, `<time>`.
- Hidden layer: one unit per class, `h_c = ReLU(bias_c + sum over terms of weight_c[term] * x[term])`.
- Output layer: fixed, `logit_c = 2 * h_c`, followed by softmax. You do not write it.

Every weight you do not write starts near zero, and the network will afterwards be trained on labelled examples starting from your weights. Make each class's unit a detector for that class: positive weights on terms that signal it, negative weights on terms that signal a similar but different class.

## Rules

- One entry per class, using exactly the class names above. Each has a `bias` in [-1, 1] and `weights`: between 1 and 30 vocabulary terms, each with a weight in [-3, 3]. Use only terms copied exactly from the vocabulary; terms not in it are discarded.
- Reply with one JSON object and nothing else, in this shape:

```json
{
  "class_units": {
    "activate_my_card": {"bias": 0.0, "weights": {"term": 1.5, "other term": -0.5}}
  }
}
```

## Vocabulary (2000 terms, most frequent first)

i
my
to
a
the
card
is
can
it
do
what
t
for
how
why
up
my card
account
you
and
money
top
transfer
can i
was
me
my account
have
top up
in
not
that
do i
there
on
get
this
payment
an
but
cash
need
from
of
be
with
i have
i need
exchange
are
charged
please
how do
can you
when
s
app
atm
am
been
fee
on my
will
use
need to
pending
if
has
where
did
that i
help
what is
long
i do
is there
is the
still
transaction
i get
made
would
pin
take
new
the app
a transfer
rate
didn
didn t
make
wrong
i was
does
how long
don
don t
charge
know
i am
i can
in my
cards
declined
exchange rate
through
do you
withdrawal
want
refund
my top
how can
see
i don
like
tell
why is
i m
m
there a
yet
just
extra
to get
go
in the
out
as
to my
at
got
tell me
the atm
to be
for a
using
one
tried
now
i made
virtual
work
some
can t
new card
when i
a fee
my pin
something
identity
get a
disposable
if i
showing
want to
<num>
to top
for my
i want
my transfer
change
received
any
statement
currencies
about
and i
it s
the exchange
card payment
i use
my money
should
currency
your
going
is it
with my
but it
check
funds
my statement
what do
i tried
hasn
hasn t
so
working
there is
virtual card
pay
a payment
the money
ago
a card
bank
a new
have a
think
made a
someone
amount
like to
help me
and it
for the
i didn
cash withdrawal
possible
i did
i would
ve
would like
back
what s
you please
did not
getting
is a
a refund
but i
by
verify
i ve
isn
isn t
into
or
change my
find
time
was charged
cancel
is my
more
am i
the card
tried to
has been
you tell
debit
does it
transfers
money to
much
my identity
use my
purchase
receive
i think
all
i just
go through
to do
is not
i got
sent
to transfer
get my
to make
able
able to
an extra
used
could
times
my new
should i
why was
fee for
what are
from my
from the
my payment
to use
balance
have to
order
please help
up my
withdraw
it take
to the
transfer to
fees
which
days
of the
a transaction
add
before
going on
mastercard
are the
after
charged a
how to
verification
was declined
an atm
card is
it is
long does
of my
phone
lost
still pending
than
to know
bought
show
t my
direct
i see
reason
the wrong
why did
my cash
another
being
cheque
it was
to verify
right
to change
today
using my
verify my
way
direct debit
activate
visa
charged for
come
deposit
us
details
will i
haven
haven t
money from
card to
while
i bought
item
many
my phone
how much
stolen
sure
transfer money
a cash
it possible
on the
to a
trying
an account
but the
had
have been
shows
they
transactions
already
credit
payments
are there
extra fee
gone
correct
do if
limit
couple
has not
make a
not working
the transfer
why my
where can
disposable virtual
went
what should
because
is still
me why
transferred
trying to
different
when will
disposable cards
physical
problem
charges
into my
is this
number
t work
and the
long will
a couple
a direct
as pending
explain
hi
my app
showing up
take to
up with
waiting
accept
cost
i top
possible to
card and
credit card
doesn
doesn t
here
reverted
cancelled
deposited
process
a disposable
account i
give
i change
morning
there any
will it
auto
auto top
keep
to me
where do
you help
i find
topping
why do
add money
i go
seems
the top
to go
charge for
i charged
noticed
this morning
was i
won
won t
amount of
apple
earlier
foreign
put
s going
take for
beneficiary
card i
days ago
let
same
says
thought
way to
a charge
a cheque
a top
been charged
only
recognize
s the
send
twice
week
with a
if my
me how
my balance
where is
friend
gbp
payment i
will my
do to
let me
my refund
some money
t know
t make
to cancel
to pay
to withdraw
transfer from
additional
an item
available
be charged
checked
few
hello
i be
i thought
money in
no
passcode
topping up
two
complete
country
information
know what
last
one of
online
out of
the cash
why am
with the
failed
i haven
the transaction
this card
top ups
ups
yesterday
at the
free
happened
never
the same
to have
uk
a virtual
card was
code
error
for me
incorrect
order a
requested
since
to add
a way
access
activate my
from a
going to
i received
rates
t see
wasn
wasn t
you have
day
me to
payment that
really
seller
the payment
arrived
could you
give me
how many
m not
please tell
the us
to exchange
wait
who
bank transfer
done
i sent
rate was
the account
a few
do not
google
i used
to activate
too
why can
abroad
applied
countries
exchange rates
i had
in a
multiple
payment was
physical card
t i
t received
t recognize
a visa
card how
see a
to see
transfer i
up in
account and
charge on
charged an
found
gone through
is showing
issue
it to
money i
need a
purchased
seem
support
to work
what i
china
get the
i deposited
i noticed
making
other
soon
t get
why hasn
a purchase
atms
came
i still
i transferred
is that
it has
seem to
why i
account but
an error
double
fee on
hi i
international
its
machine
message
my credit
now i
paid
payment is
set
so i
t have
there s
though
wanted
ago and
i know
i requested
is wrong
lost my
money back
on a
recently
steps
there are
transferring
weeks
account for
are you
because i
cancel a
cash from
delete
do that
for using
google pay
i receive
is going
rate for
received my
saw
that my
the amount
unable
waiting for
a bank
card but
card that
changed
d
everything
express
for an
for top
hello i
i make
i transfer
me what
received the
s not
service
source
these
unable to
a while
allowed
charged twice
disposable card
go about
link
me the
more than
my passcode
several
show up
taking
the right
used my
were
without
you charge
american
card in
couple of
have an
i add
look
money into
my funds
not showing
open
over
ve been
accepted
cash deposit
delivered
first
i lost
mine
name
payment on
pound
them
there was
to receive
american express
anything
did i
fix
for topping
i d
i order
keeps
rejected
s been
second
topped
was not
was wrong
with this
be able
been a
being charged
cash i
having
i exchange
this is
transfer and
transfer is
what can
you accept
a pending
a physical
apple pay
as i
completed
debit payment
even
exchanges
fee when
go to
it cost
may
missing
my virtual
some cash
the identity
there an
virtual cards
a different
age
bought something
doing
have my
mistake
salary
shown
that is
the disposable
up by
up card
was a
a withdrawal
charged extra
exchange currencies
getting declined
i wanted
it didn
know why
long do
needs
of cash
open an
ordered
source of
to take
up is
use the
why isn
your exchange
a week
added
and now
cannot
card for
did a
did my
exchanging
fiat
get it
has my
identity verification
immediately
is pending
many times
me know
my friend
my salary
not sure
payment to
recent
topped up
use a
verification code
want a
what happened
where my
ago but
am not
arrive
card has
delivery
expect
find the
i purchased
i put
i went
id
money is
my transaction
old
t seem
track
update
use it
wanted to
withdrew
would i
wrong account
automatically
can my
cancel my
else
find my
find out
get cash
got a
hold
how come
off
option
set up
something i
t do
that was
up to
updated
verified
wallet
was stolen
why does
why would
will you
a mastercard
a reason
asked
blocked
but my
daughter
do a
expire
for this
gave
longer
mean
my wallet
need my
s a
see it
see my
still not
t working
this account
why has
worked
wrong with
you support
a beneficiary
a check
a limit
app that
atm but
card pin
certain
delete my
eu
fiat currencies
get money
have not
i able
i cannot
i not
i withdrew
item i
know how
my daughter
not make
refund for
still waiting
supported
system
t go
that it
that the
the correct
the seller
think someone
to show
took
transaction i
unblock
understand
was my
actually
appears
buy
d like
even though
expires
foreign currency
from an
gave me
i keep
i paid
is an
money transfer
payment has
pending for
please explain
receive the
supposed
supposed to
the first
to order
to wait
very
visa and
what does
why are
an international
believe
dispute
get charged
i being
know where
need help
not work
place
please check
rate is
receive my
see the
send me
store
the process
the reason
think my
withdraw money
withdrawing
after i
an additional
does a
duplicate
happening
just got
looks
me a
me my
money out
not get
remember
seen
since i
to another
to buy
to send
transferring money
up as
use this
using a
verifying
went to
what currencies
a friend
a mistake
a problem
account can
both
came from
can use
close
come from
currency exchange
europe
european
fee that
few days
for some
have the
i activate
i found
it hasn
less
looking
my american
not received
now it
once
returned
someone has
status
stop
the funds
to complete
to open
up on
visa or
<num> charge
account is
account that
address
all the
and need
asked for
be a
but now
contactless
currencies can
declined i
help i
i ordered
i topped
i verify
it doesn
limits
might
money but
must
my bank
needed
new one
offer
paying
personal
reset
seeing
the pin
the problem
to expire
wait for
went through
withdrawals
would be
a <num>
again
and was
anywhere
assist
card as
charge me
explain why
figure
first time
for something
hours
i asked
i believe
i really
i should
make sure
me with
my transfers
please cancel
request
restrictions
seems to
strange
t find
the balance
to an
transfer but
usd
was cancelled
you need
a second
account number
and my
app is
at a
at an
attempted
card can
date
disappeared
do it
does my
extra charge
fees for
getting a
going through
got cash
i cancel
into the
it still
live
merchant
of a
of money
s still
shouldn
shouldn t
something wrong
t arrived
t showing
t the
think i
too many
transfer was
tried using
unblock my
was there
watch
weeks ago
where i
withdrawal is
would you
you explain
a seller
access to
another card
apple watch
can top
card what
check to
crypto
did you
extra <num>
freeze
i could
i expect
international card
like my
on with
or mastercard
password
payment in
pounds
t think
that you
this app
transaction on
transferred money
twice for
until
up but
using it
you check
adding
all of
allow
amount i
appear
as possible
bank account
between
cancel the
charges for
checking
coming
currencies are
definitely
deposited a
entered
for one
friends
from china
have any
i already
identity check
into this
long time
my apple
my details
reactivate
receive a
received a
receiving
refunded
right amount
so long
some reason
swift
t been
t want
the uk
thing
traveling
up has
urgent
wrong amount
wrong exchange
activating
am having
and mastercard
anymore
as soon
at my
atm and
couldn
couldn t
extra for
fee to
figure out
fix this
get an
i only
info
it seems
keep getting
live in
looks like
multiple times
my atm
my password
of funds
prove
quickly
restaurant
second card
sepa
showing as
shows up
soon as
t be
t remember
t use
the item
the steps
to purchase
transfer funds
try
use to
using the
visa card
what the
why have
will the
wouldn
wouldn t
and they
any way
atm withdrawal
by card
close my
currencies do
customer
decline
didnt
does the
for exchanging
from you
got charged
got declined
gotten
holding
holiday
hour
i attempted
i link
i set
it be
just made
m trying
money has
my beneficiary
my id
my purchase
not been
not there
noticed that
past
phone was
provide
return
services
someone else
something online
t understand
the fee
thought i
to delete
up verification
urgently
we
why didn
withdrawal that
wondering
about to
account to
account what
and would
aud
be pending
been declined
been waiting
broken
buy something
card from
choose
does not
flat
get one
getting cash
have i
have it
if the
instead
keeps getting
know if
making a
more money
moved
my personal
not able
nothing
okay
physical cards
pin number
problem with
purchases
rate applied
received it
recipient
sent to
shown up
stuck
t give
taken
than i
that s
the bank
the refund
things
through yet
to find
track the
transaction to
two weeks
uk account
was just
you offer
a debit
all my
am still
and how
and saw
are supported
asap
attempted to
cancel it
card expires
cash but
couple days
eur
for <num>
forgot
getting an
got my
guys
i live
if there
in another
know when
look into
me about
me money
my exchange
need the
not gone
not in
not receive
rent
requested a
revert
saying
see that
should have
suddenly
taking so
the auto
the eu
the machine
the time
then
this payment
though i
transferred some
up i
up not
up was
ve tried
verify the
with your
withdraw cash
you guys
a money
a restaurant
accept my
accounts
allowed to
am unable
an hour
are my
arrived yet
assist me
back to
be delivered
being declined
card be
card isn
card with
charged to
current
debit that
error message
for cash
for getting
from europe
had a
happens
i check
i withdraw
is about
it and
it i
it in
it should
it yet
limit for
limit on
limit to
me in
my address
my google
my name
my source
needs to
not go
on here
person
pin too
re
refund on
several times
than what
the past
the source
the virtual
think the
time i
to link
to this
transfer something
trouble
understand why
up and
was an
was incorrect
while ago
will be
withdrawal was
wrong pin
you sent
a strange
account details
account with
also
and want
app i
at all
been trying
card at
cash and
company
debit transaction
declining
denied
did the
do this
edit
fine
get this
given
happen
have tried
i forgot
i recently
i wasn
i will
in gbp
is happening
it can
it says
kind
like a
make it
maximum
me get
me where
my withdrawal
not going
not have
out what
paid with
paying with
payment and
personal details
processed
reason for
reason my
remove
s wrong
sending
stole
the charge
the verification
this transfer
up a
up for
up using
update my
what countries
what steps
when can
you know
your app
your service
a foreign
a long
adding money
ago i
an issue
another country
any fees
authorize
back into
be done
been pending
before it
card it
card today
charge that
checked my
children
could not
discount
does this
enough
fast
for adding
for withdrawing
funds come
good
how i
i saw
i try
is in
it back
it isn
it keeps
kind of
large
m still
me i
money for
money using
month
more cards
much does
my disposable
noticed a
of your
out the
pay for
pay top
people
phone is
please let
prove my
really need
same thing
says that
shopping
should be
showing in
t gone
t let
thought it
to stop
to track
today and
try to
used the
was reverted
was the
week ago
where are
withdrawal i
a duplicate
a uk
activating my
activation
and a
another account
approved
as it
assistance
at this
atm i
away
back in
be working
been reverted
before i
card will
card you
cash out
cash withdrawals
charged more
currency exchanges
do my
dont
extra pound
for transferring
france
from this
happened to
home
hours ago
how does
i entered
i never
identification
is incorrect
issue with
it worked
mail
money and
much is
my recent
myself
number of
out why
overcharged
payment but
payment from
pending payment
process for
purchased something
required
right now
said
see if
seems like
sent a
sent money
statement and
still have
still showing
stole my
take i
than once
the <num>
the country
the extra
the rate
there yet
this fee
this problem
this transaction
time it
times and
times to
to arrive
transfer failed
transfer that
transfers take
using an
vacation
well
what happens
when my
where did
which i
with me
with that
withdrawn
within
without my
worried
yet to
you can
you to
a us
actual
always
and there
app to
applied to
bank card
can get
can someone
card if
card payments
check my
come i
contacted
cost to
deal
declined when
declined why
did it
dispute a
double checked
earlier but
everything is
exchanging currencies
expected
failing
for that
for transfers
freeze my
from another
full
funds to
have no
having trouble
hey
how old
i choose
i couldn
i definitely
i fix
i took
if you
in order
instead of
is using
is your
it but
know i
know the
left
long is
machines
make my
most
my contactless
my last
my rent
need it
next
no longer
normally
of days
payment with
pending i
post
reason why
refund but
reset my
reversed
saw a
sepa transfer
show me
showing on
so why
that there
this charge
transaction is
transfer take
type
usually
verifying my
via
was made
was wondering
where the
why the
why won
withdrawal on
withdrawing cash
works
yet can
your cards
<num> days
<num> pounds
a discount
a sepa
about the
access my
account from
account was
activate it
am trying
an auto
and exchange
any money
app says
atm earlier
atm machine
bad
be to
been stolen
bit
buying
by the
can be
can this
card back
card on
card when
card won
cards and
cash in
cause
check the
checked the
checking my
checks
clear
declining my
different currency
documents
double charged
during
earlier today
exchange fee
exchanged
explain the
fail
have never
he
her
how is
i checked
in apple
in china
interested
it looks
it mean
it shows
it won
items
listed
me if
morning but
move
my home
new pin
on vacation
order to
own
pending why
per
point
possible for
rate on
recognise
saturday
see an
showing a
shows as
someone stole
something and
specific
start
statements
steps do
swift transfers
t gotten
take out
the issue
the limit
the merchant
the new
the recipient
the store
think that
to update
took out
topup
types
up limit
up option
up yet
was applied
was supposed
was trying
what kind
what this
whats
which countries
with an
within the
yesterday and
a wrong
about a
about it
abroad and
account balance
activated
age limit
app and
app shows
apply
are a
atm to
balance hasn
be in
be the
cards can
charged me
charging
correct amount
cost me
create
crypto top
do the
double check
edit my
every
exchange currency
expect to
extra fees
far
fee i
fee why
forgot my
found my
from france
get some
help my
holding and
hotel
however
i dont
i needed
i reset
is taking
issued
it did
it on
it would
item and
kids
last saturday
locations
long should
looked
made an
married
me for

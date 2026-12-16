COOPERATIVE DOOR WITH A WEDGE, PARTIALLY OBSERVABLE  (the description; all names are those of the INTERFACE)

Two agents, A and B, start in a corridor (the "hall"), A at the left end and B at the right end.
A heavy door in the corridor wall leads to a goal room. Two handle cells lie in the corridor,
handle_left and handle_right, one on each side of the door. The team succeeds when both agents
are in the goal room.

Where an agent can be: on handle_left, on handle_right, in the goal room (the place `goal`), or
in the hall. The hall is not a place of its own: an agent in the hall is at no place at all.
Both agents start in the hall. An agent is never at two places.

Skills (the executive runs exactly one skill per decision cycle):
  Goto(agent, place): walk to a handle. Possible only when `place` is a handle and nobody stands
    on it (not the other agent, and not the agent itself). The corridor is one cell wide: A,
    walking from the hall, cannot get past B to handle_right while B is on handle_left, and B,
    walking from the hall, cannot get past A to handle_left while A is on handle_right. Such a
    Goto is refused: the agent stays where it is. An agent that is in the goal room walks back
    out through the open door and is never refused in this way. In every other case the agent
    arrives: it is on `place` and nowhere else. Status: ok when the agent is on `place`
    afterwards, otherwise fail.
  Enter(agent, door): walk through the door into the goal room. Possible only while the door is
    open and the agent is not already in the goal room. It always succeeds: the agent is in the
    goal room and nowhere else. Status: always ok.
  CooperateOpen(agent, door, partner): `agent` on handle_left and `partner` on handle_right pull
    together. Possible only when they stand there and the door is closed. If the door is jammed
    (wedged or not), the pull never opens it and leaves it wedged. If the door is not jammed,
    the pull opens it with a fixed unknown probability; otherwise the pull slips and nothing
    changes. Status: ok when the door is open afterwards, otherwise fail.
  ClearJam(agent, place, door): the agent shakes the door. Possible only when the agent is on
    the handle `place` and the door is closed. Shaking a wedged door frees it with a fixed
    unknown probability. Shaking a door that is jammed but not wedged frees it with another
    fixed unknown probability (a different number). Freeing removes both the jam and the wedge.
    A shake that does not free the door changes nothing, and shaking a free door changes
    nothing. The shake gives no reading. Status: always ok.
  Inspect(agent, door): the agent looks at an indicator. Possible only while the agent is in the
    hall (at no place) and the door is closed. It changes nothing. The indicator reads shows_jam
    or shows_free. It tells the truth about whether the door is jammed with a fixed unknown
    probability, the same whether the door is jammed or free. Status: always ok.

Hidden: whether the door is jammed and whether it is wedged are never shown directly. Whether
the door starts jammed is decided at random at the start of each episode. It never starts
wedged. A wedged door is always also jammed. A failed pull looks the same whether a jam or a
slip caused it.

Observed after every skill: where each agent is, whether the door is open, the skill's status
(ok or fail), and, after Inspect only, the indicator reading. After every other skill the
indicator stays at none.

The start facts, the goal, the rewards and the discount are given in the INTERFACE.

Five probabilities are NOT given: that the door starts jammed, that a pull opens a free door,
that a shake frees a jammed door, that a shake frees a wedged door, and that the indicator
tells the truth. Model each one as a named parameter.

extensions [csv]

globals [input-key param-key seed-value pending-arrivals entered-agents cumulative-exits cumulative-entrances width-m neck-length-m duration-ticks desired-speed-m-s min-spacing-m]
turtles-own [person-id crossed-entrance? speed-factor lateral-side]

to setup
  let chosen-input input-key
  let chosen-param param-key
  let chosen-seed seed-value
  clear-all
  set input-key chosen-input
  set param-key chosen-param
  set seed-value chosen-seed
  random-seed seed-value
  set desired-speed-m-s 1.1
  set min-spacing-m 0.36
  if param-key = "slow" [set desired-speed-m-s 0.9]
  if param-key = "fast" [set desired-speed-m-s 1.3]
  if param-key = "tight" [set min-spacing-m 0.30]
  if param-key = "wide" [set min-spacing-m 0.42]
  if not member? param-key ["base" "slow" "fast" "tight" "wide"] [error "Unknown parameter candidate"]
  let meta first but-first (csv:from-file (word input-key "/meta.csv"))
  set width-m item 0 meta
  set neck-length-m item 1 meta
  set duration-ticks item 2 meta
  set-default-shape turtles "pedestrian"
  ask patches [
    set pcolor gray - 3
    if pxcor < 0 or pxcor >= neck-length-m * 10 or abs pycor <= width-m * 5 [set pcolor gray + 3]
    if pxcor = 0 and abs pycor <= width-m * 5 [set pcolor white]
    if pxcor = 10 [set pcolor orange]
  ]
  let occupants but-first (csv:from-file (word input-key "/initial_occupants.csv"))
  set pending-arrivals but-first (csv:from-file (word input-key "/arrivals.csv"))
  foreach occupants [row -> admit (item 0 row) (item 1 row) (item 2 row)]
  reset-ticks
end

to setup-demo
  if input-key = 0 or input-key = "" [user-message "Use the verified BehaviorSpace input schedule." stop]
  setup
end

to admit [source-id source-x source-y]
  create-turtles 1 [
    set person-id source-id
    setxy (source-x * 10) (source-y * 10)
    set crossed-entrance? (source-x >= 0)
    set speed-factor (0.95 + random-float 0.10)
    set lateral-side (ifelse-value (random 2 = 0) [-1] [1])
    set size 2.8
    set heading 90
    set color blue
  ]
  set entered-agents entered-agents + 1
end

to go
  if ticks >= duration-ticks [stop]
  let due filter [row -> item 0 row = ticks] pending-arrivals
  set pending-arrivals filter [row -> item 0 row > ticks] pending-arrivals
  foreach due [row -> admit (item 2 row) (item 3 row) (item 4 row)]
  repeat 2 [
    let ordered sort-by [[a b] -> [xcor] of a > [xcor] of b] (sort turtles)
    foreach ordered [pedestrian -> ask pedestrian [advance]]
  ]
  tick
end

to go-live
  if ticks >= duration-ticks [stop]
  go
  wait 0.2
end

to advance
  let half-width width-m * 5
  let target-limit max (list 0 (half-width - 1.5))
  let target-y max (list (- target-limit) (min (list target-limit ycor)))
  if xcor >= neck-length-m * 10 [set target-y ycor]
  let slope (target-y - ycor) / max (list 7 (- xcor))
  set slope max (list -0.85 (min (list 0.85 slope)))
  let step-length desired-speed-m-s * speed-factor
  let moved? false
  let alternatives (list slope (slope + lateral-side * 0.45) (slope - lateral-side * 0.45) (slope + lateral-side * 0.9) (slope - lateral-side * 0.9))
  foreach alternatives [candidate ->
    if not moved? [
      let forward-step step-length / sqrt (1 + candidate ^ 2)
      let next-x xcor + forward-step
      let next-y ycor + forward-step * candidate
      if allowed? next-x next-y [
        setxy next-x next-y
        set moved? true
      ]
    ]
  ]
  if not moved? and xcor < 0 and abs ycor > target-limit and ycor != 0 [
    let next-y ycor - (ycor / abs ycor) * step-length
    if allowed? xcor next-y [set ycor next-y]
  ]
  if xcor >= 0 and not crossed-entrance? [
    set crossed-entrance? true
    set cumulative-entrances cumulative-entrances + 1
  ]
  if xcor >= 0 [set color cyan - 2]
  if xcor >= 10 [
    set cumulative-exits cumulative-exits + 1
    die
  ]
end

to-report allowed? [next-x next-y]
  if next-y < -33.6 or next-y > 28.8 [report false]
  if next-x >= 0 and next-x < neck-length-m * 10 and abs next-y > width-m * 5 [report false]
  ; Enforce the physical throat even when a substep crosses the short neck boundary.
  if xcor < 0 and next-x >= 0 [
    let cross-y ycor + (next-y - ycor) * ((- xcor) / (next-x - xcor))
    if abs cross-y > width-m * 5 [report false]
  ]
  let here-x xcor
  let here-y ycor
  let gap min-spacing-m * 10
  let neighbors-nearby other (turtles in-radius (gap + 2))
  report not any? neighbors-nearby with [
    distancexy next-x next-y < gap and
    distancexy next-x next-y < distancexy here-x here-y
  ]
end

to-report queue-length
  report count turtles with [xcor < 0]
end

to-report active-agents
  report count turtles
end
@#$#@#$#@
GRAPHICS-WINDOW
212
12
763
473
-1
-1
7.0
1
10
1
1
1
0
0
0
1
-65
12
-34
29
1
1
1
ticks
30.0

BUTTON
12
14
192
49
Load selected run
setup-demo
NIL
1
T
OBSERVER
NIL
NIL
NIL
NIL
1

BUTTON
12
60
192
95
Run / pause
go-live
T
1
T
OBSERVER
NIL
NIL
NIL
NIL
0

MONITOR
12
111
192
156
Approach agents
queue-length
0
1
11

MONITOR
12
169
192
214
Cumulative exits
cumulative-exits
0
1
11
@#$#@#$#@
## PURPOSE

Verified-dec20 headless bottleneck calibration model. Each patch is 0.10 m; one tick is 0.20 s. The bottleneck entrance is x=0 m and model exit x=1 m. Geometry is read from each input schedule. A predeclared parameter grid and five random seeds calibrate movement and spacing on training recordings only. Owner: Osam Sami.
@#$#@#$#@
default
true
0
Polygon -7500403 true true 150 5 40 250 150 205 260 250

pedestrian
false
0
Circle -7500403 true true 30 30 240
@#$#@#$#@
NetLogo 6.4.0
@#$#@#$#@
setup-demo
@#$#@#$#@
@#$#@#$#@
@#$#@#$#@
@#$#@#$#@
default
0.0
-0.2 0 0.0 1.0
0.0 1 1.0 0.0
0.2 0 0.0 1.0
link direction
true
0
Line -7500403 true 150 150 90 180
Line -7500403 true 150 150 210 180
@#$#@#$#@
0
@#$#@#$#@

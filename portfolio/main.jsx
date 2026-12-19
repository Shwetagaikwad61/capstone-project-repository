import { createRoot } from "react-dom/client";
import { useState, useRef, lazy, Suspense } from "react";
import {
  MapPin,
  Search,
  Heart,
  ArrowRight,
  ChevronRight,
  ChevronLeft,
  UserRound,
  Utensils,
  Bike,
  Headphones,
  ShoppingBag,
  Star,
  Clock,
  Menu,
  X,
} from "lucide-react";
import { motion } from "motion/react";
import "@fontsource-variable/inter";
import "./style.css";
import csv from "./restaurants.csv?raw";
import Chat from "./Chat";
import Checkout from "./Checkout";
import { useData } from "./api";
const Dashboard = lazy(() => import("./Dashboard"));
const dishes = {
  Biryani: "Hyderabadi dum biryani",
  Pizza: "Margherita pizza",
  Burgers: "Crispy veggie burger",
  Dosa: "Masala dosa",
  Momos: "Steamed momos",
  Chinese: "Hakka noodles",
  Thali: "Paneer thali",
  Desserts: "Chocolate doughnut",
};
const shops = csv
  .trim()
  .split(/\r?\n/)
  .slice(1)
  .map((row) => {
    const [num, cuisine, rating, prep, tier] = row.split(","),
      id = +num;
    const category =
      {
        "South Indian": "Dosa",
        "North Indian": "Thali",
        Chinese: id % 2 ? "Momos" : "Chinese",
        Pizza: id % 3 ? "Pizza" : "Burgers",
      }[cuisine] || cuisine;
    const brand = [
      "Copper",
      "Royal",
      "Golden",
      "Little",
      "Urban",
      "Happy",
      "Spice",
      "Fresh",
      "Olive",
      "Ruby",
      "Honey",
      "Green",
      "Amber",
      "Lucky",
      "Sunny",
      "Saffron",
    ][(id - 1) % 16];
    const suffix = [
      "Kitchen",
      "House",
      "Garden",
      "Table",
      "Club",
      "Junction",
      "Corner",
      "Bites",
      "Cafe",
      "Express",
      "Palace",
      "Works",
      "Street",
      "Room",
      "Co",
    ][Math.floor((id - 1) / 16)];
    const distance = +(1 + ((id * 37) % 69) / 10).toFixed(1);
    return {
      id,
      name: brand + " " + suffix,
      category,
      cuisine,
      rating: +rating,
      price: 99 + 80 * tier,
      distance,
      time: Math.round(+prep + distance * 4 + 6),
      dish: dishes[category],
    };
  })
  .sort((a, b) => b.rating - a.rating);
const cuisines = [...new Set(shops.map((s) => s.cuisine))];
const home = "Home",
  browse = "Restaurants",
  predict = "Predict Delivery",
  support = "AI Support",
  profile = "Recommended for you",
  analytics = "Analytics";
function App() {
  const [page, setPage] = useState(home),
    [city, locate] = useState("Bengaluru"),
    [chat, show] = useState(false),
    [menu, toggle] = useState(false);
  const [query, search] = useState(""),
    [filters, filter] = useState({}),
    [limit, more] = useState(9);
  const [saved, save] = useState(() =>
    JSON.parse(localStorage.getItem("hearts") || "[]"),
  );
  const [shop, select] = useState(shops[0]),
    [user, choose] = useState(1);
  const rec = useData(page === profile ? "recommendations/" + user : null);
  const row = useRef(),
    results = useRef();
  const landing = page === home;
  function go(p) {
    toggle(false);
    if (p === support) return show(true);
    if (p === home) {
      search("");
      filter({});
    }
    setPage(p);
    more(9);
    window.scrollTo(0, 0);
  }
  function heart(id) {
    const next = saved.includes(id)
      ? saved.filter((x) => x !== id)
      : [...saved, id];
    save(next);
    localStorage.setItem("hearts", JSON.stringify(next));
  }
  const location = (
    <label className="location">
      <MapPin size={20} />
      <select
        aria-label="City"
        value={city}
        onChange={(e) => locate(e.target.value)}
      >
        {["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"].map((x) => (
          <option key={x}>{x}</option>
        ))}
      </select>
    </label>
  );
  const bar = (
    <form
      className="search"
      onSubmit={(e) => {
        e.preventDefault();
        results.current.scrollIntoView({ behavior: "smooth" });
      }}
    >
      {location}
      <Search size={21} />
      <input
        type="search"
        aria-label="Search restaurants"
        placeholder={
          window.innerWidth < 650
            ? "Search food"
            : "Search for restaurants, cuisines or dishes"
        }
        value={query}
        onChange={(e) => {
          search(e.target.value);
          more(9);
        }}
      />
      <button aria-label="Search">
        <ArrowRight />
      </button>
    </form>
  );
  const list =
    page === profile
      ? (rec.data || []).map((id) => shops.find((s) => s.id === id))
      : shops.filter(
          (s) =>
            [s.name, s.category, s.cuisine, s.dish]
              .join(" ")
              .toLowerCase()
              .includes(query.trim().toLowerCase()) &&
            (!filters.category || filters.category === s.category) &&
            (!filters.Cuisine || filters.Cuisine === s.cuisine) &&
            (!filters.saved || saved.includes(s.id)) &&
            (!filters.Price || s.price <= filters.Price) &&
            (!filters.Rating || s.rating >= filters.Rating) &&
            (!filters.Time || s.time <= filters.Time),
        );
  function change(key, value) {
    filter({ ...filters, [key]: value });
    more(9);
  }
  return (
    <>
      <div className={landing ? "hero" : "top"}>
        <nav>
          <button className="logo" onClick={() => go(home)}>
            <Utensils />
            OrderWise
          </button>
          {location}
          <div className={"links " + (menu ? "opened" : "")}>
            {[home, browse, predict, support, analytics].map((p) => (
              <button
                className={page === p ? "active" : ""}
                key={p}
                onClick={() => go(p)}
              >
                {p}
              </button>
            ))}
          </div>
          <button
            className="avatar"
            title={profile}
            aria-label={profile}
            onClick={() => go(profile)}
          >
            <UserRound size={21} />
          </button>
          <button
            className="mobile"
            aria-label="Navigation"
            onClick={() => toggle(!menu)}
          >
            {menu ? <X /> : <Menu />}
          </button>
        </nav>
        {landing && (
          <div className="center">
            <h1>OrderWise</h1>
            <p>Discover great food. Predict smarter deliveries.</p>
            {bar}
          </div>
        )}
      </div>
      <main>
        {landing && (
          <>
            <div className="grid md:grid-cols-3 gap-4 actions">
              {[
                [
                  ShoppingBag,
                  "Order Online",
                  "Explore restaurants and food",
                  browse,
                ],
                [Bike, predict, "Check ETA and cancellation risk", predict],
                [Headphones, support, "Get help with your order", support],
              ].map(([Icon, title, hint, target]) => (
                <motion.button
                  whileHover={{ y: -4 }}
                  key={title}
                  onClick={() => go(target)}
                >
                  <span>
                    <Icon size={27} />
                  </span>
                  <div>
                    {title}
                    <small>{hint}</small>
                  </div>
                  <ChevronRight size={19} />
                </motion.button>
              ))}
            </div>
            <div className="line">
              <h2>What’s on your mind?</h2>
              {[-1, 1].map((n) => (
                <button
                  className="round"
                  aria-label={n < 0 ? "Previous" : "Next"}
                  key={n}
                  onClick={() =>
                    row.current.scrollBy({ left: n * 320, behavior: "smooth" })
                  }
                >
                  {n < 0 ? <ChevronLeft /> : <ChevronRight />}
                </button>
              ))}
            </div>
            <div className="foods" ref={row}>
              {Object.keys(dishes).map((k) => (
                <button
                  key={k}
                  aria-pressed={filters.category === k}
                  onClick={() => {
                    search("");
                    filter(filters.category === k ? {} : { category: k });
                    more(9);
                    results.current.scrollIntoView({ behavior: "smooth" });
                  }}
                >
                  <img src={"/" + k + ".jpg"} alt="" />
                  {k}
                </button>
              ))}
            </div>
          </>
        )}
        {page === predict ? (
          <Checkout
            {...{ shop, shops, select, city, location }}
            key={shop.id + city}
          />
        ) : page === analytics ? (
          <Suspense fallback="Loading charts…">
            <Dashboard />
          </Suspense>
        ) : (
          <>
            {page === browse && bar}
            <section ref={results}>
              <div className="line">
                <h2>{landing ? "Popular restaurants in " + city : page}</h2>
                {page !== profile && (
                  <button className="accent" onClick={() => go(profile)}>
                    For you →
                  </button>
                )}
              </div>
              {page === profile ? (
                <>
                  <select
                    aria-label="Sample profile"
                    value={user}
                    onChange={(e) => choose(e.target.value)}
                  >
                    {[1, 2, 3].map((i) => (
                      <option key={i} value={i}>
                        Sample customer {i}
                      </option>
                    ))}
                  </select>
                  <p className="my-5">
                    We use ratings at similar restaurants to rank places you
                    haven’t rated yet.
                  </p>
                  {rec.error
                    ? "Recommendations unavailable. Check FastAPI."
                    : !rec.data
                      ? "Finding your five picks…"
                      : ""}
                </>
              ) : (
                <div className="filters">
                  {Object.entries({
                    Rating: [4, 4.5],
                    Cuisine: cuisines,
                    Price: [200, 300, 400],
                    Time: [30, 45, 60],
                  }).map(([k, opts]) => (
                    <select
                      key={k}
                      aria-label={k}
                      value={filters[k] || ""}
                      onChange={(e) => change(k, e.target.value)}
                    >
                      <option value="">{k}</option>
                      {opts.map((v) => (
                        <option key={v} value={v}>
                          {k === "Price"
                            ? "Up to ₹" + v
                            : k === "Rating"
                              ? v + " ★ & above"
                              : k === "Time"
                                ? v + " min or less"
                                : v}
                        </option>
                      ))}
                    </select>
                  ))}
                  <button
                    aria-pressed={!!filters.saved}
                    onClick={() => change("saved", !filters.saved)}
                  >
                    ♡ Favourites
                  </button>
                  {(query || Object.values(filters).some(Boolean)) && (
                    <button
                      onClick={() => {
                        search("");
                        filter({});
                      }}
                    >
                      Clear {filters.category}
                    </button>
                  )}
                </div>
              )}
              <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-6">
                {list.slice(0, limit).map((s) => (
                  <article key={s.id}>
                    <button
                      className="w-full text-left"
                      onClick={() => {
                        select(s);
                        go(predict);
                      }}
                    >
                      <img
                        loading="lazy"
                        src={"/" + s.category + ".jpg"}
                        alt={s.dish}
                      />
                      <strong>10% OFF · WISE10</strong>
                      <div className="p-4">
                        <div className="line">
                          <h3>{s.name}</h3>
                          <b>
                            {s.rating} <Star size={13} fill="white" />
                          </b>
                        </div>
                        <p>
                          {s.cuisine} · {s.dish}
                        </p>
                        <small className="flex items-center gap-2">
                          <Clock size={15} />
                          {s.time} min · {s.distance} km{" "}
                          <span className="ml-auto">₹{s.price} for one</span>
                        </small>
                      </div>
                    </button>
                    <button
                      className="heart"
                      aria-label={"Save " + s.name}
                      aria-pressed={saved.includes(s.id)}
                      onClick={() => heart(s.id)}
                    >
                      <Heart
                        size={19}
                        fill={saved.includes(s.id) ? "currentColor" : "none"}
                      />
                    </button>
                  </article>
                ))}
              </div>
              {!list.length && page !== profile && (
                <p>No matches. Try another dish or clear filters.</p>
              )}
              {limit < list.length && (
                <button className="primary" onClick={() => more(limit + 9)}>
                  Show more restaurants
                </button>
              )}
            </section>
          </>
        )}
      </main>
      <footer>
        OrderWise · Great food. Smarter decisions.
        <small>
          Demo menus, locations, offers and distances · No real orders
        </small>
      </footer>
      <Chat open={chat} setOpen={show} />
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);

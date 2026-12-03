# Programming Learning History

A year-by-year record of what Pavan actually studied and built, reconstructed
from his question history between May 2023 and October 2026. It exists so that
questions like "when did I learn Spring Boot?" or "what was I working on in
2024?" can be answered from evidence rather than guessed.

## 2023 — Fundamentals

Focus: Java, Spring, C#, DSA, and the first real project.

### Data Structures and Algorithms

Started with structured DSA study in Java, working through Hindi YouTube
playlists. Topics included binary tree traversals and queue operations.

### C#

An employee-management assignment covering name validation, basic salary,
department number, an auto-generated readonly employee number, multiple
constructors, and a `GetNetSalary()` method. Later .NET topics: passing by
reference, Entity Framework, ORM, LINQ, the `Object` base class, numeric type
ordering, ASP.NET MVC validation, boxing, collections, `ThreadStart`, and
`System.Single`.

### Java and OOP

OOP pillars, modularity, integer ranges, `int` vs `long`, thread starvation, the
JDB debugger, `Integer` caching, and `==` versus `.equals()`. Programs written:
Armstrong number, string palindrome, and `toString()` formatting.

### Spring, Hibernate and JSP

`@Controller`, HQL, JSP scopes and lifecycle, `@Table`, the JDBC sequence,
`DispatcherServlet`, Spring Data `@Query`, stored procedures, Spring modules,
and unit testing.

Spring Boot specifically: dependency injection, inversion of control, Spring
Initializr, cross-cutting concerns, Spring Data repositories, `@Autowired`,
JavaBeans, `application.properties`, executable JAR deployment, JSP includes,
and ViewResolver. Also constructor dependency injection using Book and Author.

### Gym Management System

The first substantial project. Started as a combined gym-management and
health-tracking system covering memberships, attendance, payments, scheduling,
personalised health guidance, automation, reports, third-party integrations,
wearables, privacy and support — then deliberately narrowed by removing the
health-tracking scope to keep it focused.

Frontend work in React and Bootstrap: AdminNavbar, member navigation,
TrainNavbar, a sidebar conversion, and routes for profiles, plans, workouts,
diet and orders.

### Tooling and Process

Git, GitHub, Mercurial, SVN, continuous integration, version control concepts,
and `git reset --hard`. Software engineering topics: project failure factors,
quality attributes, system analysis, and the first step of the SDLC.

### SQL

MySQL table creation and debugging — including error 1064 caused by using an
invalid `Number` type instead of `INT` — plus supplier and department tables.

## 2024 — React, Spring Boot, HRMS

Focus: moving from exercises to applications.

### React

- **SproutWell** — a responsive navbar with tree search UI, Home / About Us /
  Contact Us, social icons, a hamburger menu below 600px, and `react-icons`
- **Todo application** — TodoContext, export/import problems, `useTodo` errors,
  and full CRUD with toggle-complete

### Java

Recursion to reverse a string — with a strong preference for keeping his own
approach and fixing it rather than replacing it. Queue implementation and
indexing bugs. LeetCode: Circular Queue (#622), Queue using two Stacks (#232),
and Stack using two Queues (#225).

### Django HRMS

Django 4.0.6, Python 3.12, MySQL, Django REST Framework, Gmail SMTP, templates
and static/media handling. Errors solved: an `ALLOWED_HOSTS` environment
variable `.split()` problem, and an `mysqlclient` / `_mysql` import failure.

### C# / .NET HRMS

Modules for employees, attendance, leave, payment, department, login, users, job
history and menu resources with `.resx` files. Problems: blocked downloaded
`.resx` files and missing `Microsoft.ReportViewer.WinForms` and RDLC report
components.

### Spring Boot Employee CRUD

Java 17, Spring Boot 3.3.2, JPA/Hibernate, MySQL, Lombok and REST APIs. Fixed:
a move from H2 to MySQL, a stray semicolon after `@GeneratedValue`, the
deprecated `com.mysql.jdbc.Driver`, a missing `@Service`, and a misplaced brace.
Added `PUT /employees/{id}` over a `JpaRepository<EmployeeEntity, Long>`.

## 2025 — Advanced Frontend, Animation, Backend Depth

Focus: real frontend craft, animation, and the first production-shaped backends.

### React Architecture

A task-assignment application with employee tasks, localStorage, status flags,
and separate admin and employee dashboards. The main bug — tasks saved but the
dashboard not updating — was fixed through immutable state updates, a local task
object, AuthContext data, optional chaining and empty states.

A product store with React Router (HomePage, CreatePage, Navbar), Chakra UI
removed in favour of screenshot-matching, dark mode, and a Zustand store with
`createProduct`, validation, a POST to `/api/products`, and appending the created
product to state.

### Animation

- A café/coffee shop UI with sticky-note review cards, 3D curves, Swiper
  carousel, Framer Motion, tilt and shadows
- GSAP and ScrollTrigger: word-by-word H1 animation, bottom-to-top reveals, and
  a per-field animated form
- A wine site with moving clouds, ping-pong movement, a 120-second slow
  animation, curved wave quote scrolling, and a bottle animation tied to scroll
  position
- Staggered `.item` fade and slide timelines with x movement, rotation and scale
- MollyClub screenshot recreation with React, Tailwind and GSAP

### JavaScript Algorithms

Next permutation, inversion count, counting a distinct union with `Set`, array
rotation, rearranging positives and negatives, zero-sum subarrays, factorial of
digits, and recursion — usually requested with "explain like I am a beginner".

### Backend

- Express, Mongoose and MongoDB Atlas, including deprecated driver options and
  a `bad auth` failure traced to `.env` credentials and network access
- Laravel with WAMP and MariaDB: Composer setup, optimised autoload, a missing
  PDO driver, and the MySQL key-too-long problem fixed with
  `Schema::defaultStringLength(191)`
- An e-commerce backend in TypeScript with Knex, PostgreSQL and Objection.js —
  cart CRUD, stock checks, subtotals, product enrichment, transactions and
  guest-to-user cart merge. Problems found in review: a missing
  `ProductModel.findByIds`, an unsafe cart merge, inconsistent error classes,
  missing validation, and transaction-safety concerns

### WordPress

Theme development from scratch, interview preparation, Contact Form 7 styling,
Elementor hover states, and a custom theme — BhishmaTheme — using a singleton
with header and footer menus, where a namespaced class resolution problem
(`BHISHMA_THEME\Inc\Menus`) had to be debugged.

## 2026 — Production Work and AI

### January – April 2026

WordPress and Elementor client work: a Three.js tooth graphic that rendered
nothing until the container was given `height: 100vh`; autoplay video attributes;
a page-wide rainbow background applied through `body.page-id-{ID}`;
WooCommerce shipping rules; vertical product thumbnails; and script fonts.

Next.js: SWC and how it replaced Babel, JS/JSX/TS/TSX compilation, the Rust
implementation, and `.babelrc` fallback behaviour. A build error where
`@/components/Banner` failed to resolve, traced through file path, filename
case, and the alias config in `jsconfig.json` / `tsconfig.json`.

Also: the LUXE React and Tailwind site, biidbites.in membership UI in Elementor,
a Swiggy-style project where the absence of a public API led to CORS/403 issues
and a backend-proxy approach, DGCA drone viva preparation, and a drone/UAV CV.

Rat in a Maze — Java backtracking, with a standard solution, an alternative, and
the shortest path.

### May 2026 onward — Privy Stays

See `projects/privystays.md`. The technologies learned here are Next.js,
TypeScript in depth, Payload CMS, Fastify, PostgreSQL, Supabase, Redis, Firebase
Authentication, shadcn/ui and Vercel — plus payment and PMS integration,
security review, SEO and performance work.

### Mid 2026 onward — AI

See `learning/ai-engineering.md`, `learning/prompting.md` and
`projects/bhishma.md`.

## The Pattern Across All Four Years

Pavan's questions moved steadily from syntax to systems:

```text
2023  syntax, language features, exercises
2024  CRUD applications, framework wiring, debugging
2025  frontend architecture, animation, backend data modelling
2026  production platforms, payments, security, architecture, AI agents
```

Two habits are consistent throughout, and both are worth preserving:

- **"Don't change my approach, just fix it."** He prefers his own structure
  debugged rather than replaced — seen in Java recursion, GSAP, React components
  and CMS work.
- **Exact recreation.** When matching a design he wants the same text and
  images preserved and only the requested part changed.

## Details to Confirm Later

- Whether the C# and Django HRMS projects were completed or abandoned
- Which of these projects have surviving code worth showing in a portfolio
- Whether the e-commerce backend review findings were fixed
